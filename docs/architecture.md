# Running the pipeline in production on AWS

**Question:** how would this pipeline run on terabytes of transaction history while scoring payments in real time?

**Assumptions** (to be confirmed with the business):
- thousands of transactions per second at peak
- the model must answer within about 50 ms, because it sits inside the payment flow
- data must stay in the EU (eu-central-1)
- confirmed fraud labels arrive days or weeks later, from analysts and chargebacks

## Architecture

![Architecture: real-time path, streaming and storage, offline path](architecture.png)

*Numbers on the boxes match the sections below. Editable source: [architecture.svg](architecture.svg).*

There are two paths. The **real-time path** must be fast and always available. The **offline path** handles the heavy work (terabytes, training) and can take hours. They share one data lake, and one set of feature definitions.

## 1. Ingestion

The payment service publishes every transaction to **Kinesis Data Streams**. **Data Firehose** writes the stream to **S3** as Parquet, partitioned by date, and the **Glue Data Catalog** makes it queryable with Athena.

*Why:* fully managed, scales by adding shards, and the data can be replayed to rebuild features. If SurePay already runs Kafka, **Amazon MSK** does the same job and reuses the existing tooling. Parquet instead of CSV: columnar and compressed, so Spark reads only the columns it needs. At terabyte scale that is the difference between minutes and hours.

## 2. Features: one definition, two paths

Today's features (amount, hour, type) come from the transaction itself, so the endpoint can compute them. No feature store is needed for v1.

Real fraud signals depend on history, for example "transactions from this account in the last hour" or "amount compared with this account's usual amount". For those:
- **Managed Service for Apache Flink** computes rolling aggregates from the stream and writes them to the **SageMaker Feature Store online store** (millisecond reads).
- The Feature Store's **offline store** in S3 keeps the same values over time, so training can use what was known at the moment of each transaction (point-in-time correct, so no leakage).

*Why:* the biggest production risk is training/serving skew. One feature definition feeding both stores avoids it. Part 1 applies the same principle: the features are saved inside the model pipeline.

## 3. Training at scale

**SageMaker Pipelines** runs the same container image built in Part 1 (stored in **ECR**): validate, split, train, evaluate, register. **EMR Serverless** (Spark) prepares the training data from the lake.

- **Terabytes in, a sample out.** Isolation Forest looks at only 256 rows per tree, so training on terabytes adds cost, not accuracy. Spark does the heavy part: joins, features, and a representative sample (for example the last 30 days). Training itself is then small and cheap.
- **Quality gate.** A new model is registered in the **Model Registry** only if its average precision on recent labelled data is not worse than the production model's. Deployment needs an approval.
- **Reproducible.** Each model version records the image digest, the S3 data snapshot, the git commit and the config. This extends what Part 1 already records per run (data fingerprint, git commit, config, library versions) and attaches it to the registry entry.
- **When to retrain:** on a schedule (EventBridge, weekly) or when monitoring detects drift.

*Why SageMaker Pipelines rather than Airflow (MWAA):* everything here is ML steps, and it integrates natively with the Model Registry and endpoints. MWAA makes sense once the pipeline has many non-ML dependencies.

## 4. Real-time serving

The payment service calls a **SageMaker real-time endpoint** before authorising a payment. The endpoint runs the saved pipeline (features + forest) and returns a score. A separate **decision service** turns the score into allow / review / block, using thresholds and business rules held in config.

- **Model and decision are separate.** Risk teams can change thresholds or alert budgets without redeploying the model.
- **Safe rollout.** A new model first runs in **shadow mode** (scores logged, no effect on decisions), then gets a small **canary** share of traffic, then all of it. SageMaker production variants support this.
- **Reliability.** Autoscaling across multiple availability zones. On a timeout the decision service **falls back to rules**, so a model outage never blocks payments. Whether to fail open or closed is a business decision.

*Why an endpoint rather than embedding the model in the payment service:* embedding saves a network hop (a few ms), but ties model releases to payment-service releases. An Isolation Forest scores in about a millisecond, so the hop is affordable, and separate ownership is worth more. If latency became critical, embedding is the fallback option.

## 5. Monitoring and the feedback loop

- **Service health:** latency, errors and throughput in **CloudWatch**, with alarms.
- **Model health, before labels arrive:** **Model Monitor** compares live inputs and the score distribution with the training data. The alert rate is the earliest warning: if the share of flagged payments doubles overnight, something changed.
- **Model quality, after labels arrive:** analyst decisions and chargebacks land in S3 and are joined back to past scores, which gives real precision and recall per week.
- **Next model:** these labels are the path to a **supervised model** (for example gradient boosting). With labels it would outperform an unsupervised Isolation Forest, which then remains useful for new fraud patterns that have no labels yet.

## 6. Security and compliance

EU region only; encryption with **KMS** everywhere; services in a **VPC** with private endpoints; account IDs tokenised before reaching the lake; access to raw data through **Lake Formation** with least-privilege IAM roles; every model decision logged for audit and explainability.

## Known gaps, and how I would close them

- **Reasons for a flag.** Analysts and auditors need to know why a payment was stopped; Isolation Forest gives only a score. Return the top contributing features with each score.
- **Biased labels.** A blocked payment never shows whether it was really fraud, so the model learns only from what it let through. Analysts review a random sample of blocked payments.
- **Latency budget.** "50 ms" is a promise only once measured: split it across network, features, model and decision, and load test at 10x peak before launch.
- **New accounts.** No history means empty history features: defaults plus rules until the account has activity.

## What I would build first

1. Batch pipeline on SageMaker with the Part 1 image, and the registry with a quality gate.
2. Endpoint in shadow mode next to the existing rules, to measure real alert rates and latency.
3. Streaming features and the feature store, once the first history-based features are designed.
4. The label feedback loop, then a supervised model.
