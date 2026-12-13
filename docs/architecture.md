# Running the pipeline in production on AWS

**Assumptions** (to confirm with the business): thousands of payments per second at peak; an answer within about 50 ms, because the payment waits for it; data stays in the EU; fraud labels arrive days or weeks later.

![Architecture: real-time path, streaming and storage, offline path](architecture.png)

## 1. Ingestion

The payment service publishes every transaction to **Kinesis Data Streams**. **Data Firehose** writes the stream to **S3** as Parquet, and the **Glue Data Catalog** makes it queryable.

*Why:* storage and (later) Flink can read the same stream independently. Kinesis is simpler to run than Kafka (MSK). S3 is cheap for terabytes, and Parquet lets Spark read only some columns. Kinesis can deliver an event twice, so the Spark job and Flink remove duplicates on `transaction_id`.

## 2. Features

Today's features (amount, hour, type) come from the payment itself, so the first version needs no feature store. Phase 2 adds account history, such as "payments in the last hour". **Managed Flink** keeps these counts up to date within seconds and writes them to **SageMaker Feature Store**: latest values (online) for live payments, full history (offline) for training.

*Why:* training and live scoring use the same values. Training may only use values known at payment time.

## 3. Training with SageMaker Pipelines

The first step reduces terabytes to a sample; the next three run the Part 1 image from **ECR**, tested locally (`make sagemaker-smoke`) but not on AWS.

| Step | Runs as | What it does |
|---|---|---|
| Join and sample | EMR Serverless step | Spark job (to build) |
| Validate and split | Processing job | `paysim prepare` |
| Train, set threshold | Training job | `paysim fit` |
| Report on test data | Processing job | `paysim evaluate` |
| Quality gate | Condition step | compares metrics (to build) |
| Register | Model Registry | waits for manual approval (to build) |

- **Sampling.** Each tree sees only 256 rows, so a sample should be enough. I would test several sizes.
- **Fair metrics.** The sample keeps all fraud but only some normal payments. Each kept normal payment must then count for several, or precision looks too good. Part 1 does not support such weights yet.
- **Quality gate.** On recent labelled weeks, a new model must beat the production model and a simple "sort by amount" rule, which [beat the forest on later data](results.md#time-split).

*Why EMR Serverless, not Glue:* both run Spark without a cluster to manage, but only EMR Serverless has a built-in Pipelines step. *Why not Airflow (MWAA):* Pipelines starts the Spark job too and feeds the registry.

## 4. Real-time serving

The payment service calls a **decision service** on **ECS Fargate**. This service gets a score and model version from a **SageMaker real-time endpoint**, applies rules and the threshold, and returns allow, review or block. In phase 2 it also reads account features and sends them to the endpoint.

- **Threshold.** Each model carries its own, and deployment copies it to the decision service. Risk teams can override it there, per model version, and must re-set it regularly on recent traffic.
- **Safe rollout.** A new version first gets a copy of live traffic and its answers are only logged (*shadow*). Then it serves a small share of payments (*canary*), with automatic rollback on alarms.
- **Reliability.** At least two instances in two Availability Zones, sized for peak because autoscaling takes minutes. On a timeout, only rules apply.
- **Latency.** Scoring takes about 3 ms on a laptop (99% finish under 10 ms). The full path needs a load test.

*Why Fargate, not Lambda:* its tasks are always running, so there are no cold starts inside the 50 ms. *Why a SageMaker endpoint:* SageMaker can copy live traffic to a new model and deploy from the registry; on ECS I would have to build both. A model inside the payment service would tie their releases together.

## 5. Monitoring and feedback

After answering, the decision service logs ID, features, score, version and decision to S3 through Firehose.

- **Before labels arrive:** a daily Evidently job compares inputs, scores and alert rate with the training data. Large changes (drift) raise a CloudWatch alarm. I use Evidently because SageMaker Model Monitor is [closed to new customers](https://docs.aws.amazon.com/sagemaker/latest/dg/model-monitor-availability-change.html).
- **After labels arrive:** analyst decisions and chargebacks land in S3 and are joined on `transaction_id`, for weekly precision and recall.
- **Response:** a person investigates and may retrain. EventBridge also starts a weekly run; a person approves every release.

## 6. Security

Separate accounts for development, staging and production, KMS encryption, private networking, least-privilege IAM, and account IDs replaced by tokens before they reach S3. Legal should confirm what GDPR (automated decisions) and DORA (IT resilience) require.

## Build order and known gaps

1. **Pipeline,** with registry and quality gate.
2. **Endpoint in log-only mode:** today's rules decide; I measure alerts and latency. The image needs a web server.
3. **Labels, then a supervised model.** Analysts must check some blocked payments, or these get no label.
4. **History features** (phase 2), and a reason for each flag: analysts need more than a score.
