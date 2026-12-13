# Running the pipeline in production on AWS

**Assumptions** (to confirm with the business): thousands of payments per second at peak; an answer within about 50 ms, because it sits inside the payment flow; data stays in the EU (eu-central-1); fraud labels arrive days or weeks later, from analysts and chargebacks.

![Architecture: real-time path, streaming and storage, offline path](architecture.png)

*Box numbers match the sections. Source: [architecture.svg](architecture.svg).*

## 1. Ingestion

The payment service publishes every transaction to **Kinesis Data Streams**. **Data Firehose** writes the stream to **S3** as Parquet, partitioned by date, and the **Glue Data Catalog** makes it queryable.

*Why:* fully managed, and Parquet lets Spark read only the columns it needs. Kinesis can deliver an event twice, so every consumer removes duplicates on `transaction_id`. If SurePay already runs Kafka, **MSK** does the same job.

## 2. Features: one definition, two paths

Today's features (amount, hour, type) come from the payment itself, so v1 needs no feature store. Real fraud signals need history, such as "payments from this account in the last hour". For those, **Managed Flink** computes rolling values and writes them to **SageMaker Feature Store**: the online store serves the endpoint, the offline store keeps history for training.

*Why:* the biggest risk is training/serving skew, and one definition feeding both stores avoids it. Training must join each payment to the values known *at that moment*, or the future leaks in. Streaming features lag by seconds, so a fast burst of payments also needs a simple rate rule.

## 3. Training at scale with SageMaker Pipelines

**EMR Serverless** (Spark) joins and samples the lake. Then **SageMaker Pipelines** runs the Part 1 image from **ECR**, one command per step:

| Step | SageMaker job | Command |
|---|---|---|
| Validate and split | Processing | `paysim prepare` |
| Train, set threshold | Training | `paysim fit` |
| Report on test data | Processing | `paysim evaluate` |
| Quality gate | Condition step | reads `metrics.json` |
| Register | Model Registry | status `PendingManualApproval` |

- **What is proven.** `make sagemaker-smoke` runs the three commands in separate containers with SageMaker's `/opt/ml` folders, Parquet input and no network, and gets the same metrics as `paysim train`. This is a local simulation; it has not run on AWS.
- **Terabytes in, a sample out.** The forest uses 256 rows per tree, so training on everything adds cost, not accuracy. Evaluation keeps every fraud case and reweights the sampled normal payments.
- **Quality gate.** A candidate must beat the production model *and* a simple "sort by amount" rule on recent labelled weeks. In Part 1's time split that rule beat the forest, so this matters. A person approves, then CI/CD deploys.
- **Reproducible.** Each version records image digest, data snapshot, git commit and config. **MLflow** compares runs.

*Why not Airflow (MWAA):* every step here is an ML step, and Pipelines integrates with the registry.

## 4. Real-time serving

The payment service calls a **decision service**, which calls a **SageMaker real-time endpoint**. The endpoint returns a score and model version; the decision service returns allow, review or block.

- **One owner for the threshold.** The model ships with the threshold tuned in Part 1 as its default. Risk teams can override it without a deployment, but only per model version, because scores are not comparable between versions.
- **Safe rollout.** First a **shadow variant**: it gets a copy of live traffic and its answers are only logged. Then a **canary** through deployment guardrails, with automatic rollback on CloudWatch alarms.
- **Reliability.** At least two instances in two Availability Zones, sized for peak, because autoscaling takes minutes. On a timeout the decision service falls back to rules. Failing open or closed is a business decision.
- **Latency and cost.** One payment takes about 3 ms to score with the Part 1 model (p99 under 10 ms, on a laptop), so a network hop fits in 50 ms. The always-on endpoint is likely the main ML cost. Load test at peak before launch.

*Why not embed the model in the payment service:* it saves a hop, but ties every model release to a payment release. *Still to build:* the web server SageMaker expects (`/ping`, `/invocations`); serving was out of scope for Part 1.

## 5. Monitoring and the feedback loop

- **Every decision is logged to S3**: transaction ID, features, score, model version, decision.
- **Before labels arrive:** a daily Processing job compares inputs, scores and alert rate with the training data (Evidently) and raises a CloudWatch alarm. I avoid SageMaker Model Monitor because AWS closed it to new customers; if SurePay already uses it, it can stay.
- **After labels arrive:** join them to the logged scores for weekly precision and recall.
- Drift leads to an investigation and a *candidate* model, never an automatic release. **Rollback** is redeploying the previous approved version.

## 6. Security and compliance

Separate dev, staging and production accounts, built with Terraform. KMS encryption, private VPC endpoints, least-privilege IAM, **Lake Formation** for raw data, account IDs tokenised before the lake. Legal should confirm the GDPR rules on automated decisions and the DORA resilience rules.

## Known gaps

- **Reasons for a flag.** Analysts need to know why a payment was stopped; the forest gives only a score. Return the top contributing features.
- **Biased labels.** A blocked payment never shows if it was really fraud. Let analysts review a random sample of them.

## What I would build first

1. The three steps on SageMaker Pipelines, with the registry and quality gate.
2. The endpoint as a shadow next to today's rules, to measure real alert rates and latency.
3. The label loop, then a supervised model. The forest stays useful for fraud patterns without labels.
4. Streaming features and the feature store.
