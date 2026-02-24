"""
AWS CDK Stack — HR Recruitment Bot on SageMaker + Supporting Services
Provisions:
  - SageMaker Endpoint (model inference)
  - OpenSearch Serverless (vector store)
  - ElastiCache Redis (session/checkpointing)
  - DynamoDB (long-term memory)
  - S3 (document storage)
  - ECR + ECS Fargate (API server)
  - API Gateway
  - Cognito (auth)
  - CloudWatch (observability)
  - Secrets Manager
"""

import aws_cdk as cdk
from aws_cdk import (
    aws_sagemaker as sagemaker,
    aws_opensearchserverless as aoss,
    aws_elasticache as elasticache,
    aws_dynamodb as dynamodb,
    aws_s3 as s3,
    aws_ecs as ecs,
    aws_ecs_patterns as ecs_patterns,
    aws_ecr as ecr,
    aws_ec2 as ec2,
    aws_apigateway as apigw,
    aws_cognito as cognito,
    aws_secretsmanager as secretsmanager,
    aws_iam as iam,
    aws_logs as logs,
    aws_cloudwatch as cloudwatch,
    Duration, RemovalPolicy, CfnOutput,
)
from constructs import Construct


class HRBotStack(cdk.Stack):
    def __init__(self, scope: Construct, construct_id: str, **kwargs):
        super().__init__(scope, construct_id, **kwargs)

        # ── VPC ──────────────────────────────────────────
        vpc = ec2.Vpc(
            self, "HRBotVPC",
            max_azs=2,
            nat_gateways=1,
            subnet_configuration=[
                ec2.SubnetConfiguration(name="Public", subnet_type=ec2.SubnetType.PUBLIC, cidr_mask=24),
                ec2.SubnetConfiguration(name="Private", subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS, cidr_mask=24),
            ],
        )

        # ── S3: Document Storage ─────────────────────────
        hr_docs_bucket = s3.Bucket(
            self, "HRDocuments",
            bucket_name=f"hr-recruitment-docs-{self.account}",
            versioned=True,
            encryption=s3.BucketEncryption.S3_MANAGED,
            removal_policy=RemovalPolicy.RETAIN,
            lifecycle_rules=[
                s3.LifecycleRule(
                    transitions=[
                        s3.Transition(
                            storage_class=s3.StorageClass.INFREQUENT_ACCESS,
                            transition_after=Duration.days(90),
                        )
                    ]
                )
            ],
        )

        # ── DynamoDB: Long-Term Memory ───────────────────
        memory_table = dynamodb.Table(
            self, "HRBotMemory",
            table_name="hr-bot-memory",
            partition_key=dynamodb.Attribute(name="session_id", type=dynamodb.AttributeType.STRING),
            billing_mode=dynamodb.BillingMode.PAY_PER_REQUEST,
            time_to_live_attribute="ttl",
            removal_policy=RemovalPolicy.RETAIN,
            point_in_time_recovery=True,
        )

        # ── ElastiCache Redis: Session Checkpointing ─────
        redis_sg = ec2.SecurityGroup(self, "RedisSG", vpc=vpc, allow_all_outbound=True)
        redis_subnet_group = elasticache.CfnSubnetGroup(
            self, "RedisSubnetGroup",
            description="Redis subnet group",
            subnet_ids=[s.subnet_id for s in vpc.private_subnets],
        )
        redis_cluster = elasticache.CfnReplicationGroup(
            self, "RedisCluster",
            replication_group_description="HR Bot LangGraph Checkpointing",
            engine="redis",
            engine_version="7.1",
            cache_node_type="cache.t3.medium",
            automatic_failover_enabled=True,
            num_cache_clusters=2,
            cache_subnet_group_name=redis_subnet_group.ref,
            security_group_ids=[redis_sg.security_group_id],
            at_rest_encryption_enabled=True,
            transit_encryption_enabled=True,
        )

        # ── OpenSearch Serverless: Vector Store ──────────
        opensearch_collection = aoss.CfnCollection(
            self, "HRVectorStore",
            name="hr-documents",
            type="VECTORSEARCH",
            description="HR document embeddings for RAG",
        )

        # Security policies for OpenSearch Serverless
        aoss.CfnEncryptionPolicy(
            self, "OSEncryptionPolicy",
            name="hr-documents-encryption",
            type="encryption",
            policy='{"Rules":[{"ResourceType":"collection","Resource":["collection/hr-documents"]}],"AWSOwnedKey":true}',
        )
        aoss.CfnNetworkPolicy(
            self, "OSNetworkPolicy",
            name="hr-documents-network",
            type="network",
            policy='[{"Rules":[{"ResourceType":"collection","Resource":["collection/hr-documents"]}],"AllowFromPublic":false,"SourceVPCEs":["vpce-placeholder"]}]',
        )

        # ── SageMaker: Cross-Encoder Reranker Model ──────
        # Deploy reranker as SageMaker endpoint for production inference
        reranker_model = sagemaker.CfnModel(
            self, "RerankerModel",
            execution_role_arn=self._create_sagemaker_role().role_arn,
            primary_container=sagemaker.CfnModel.ContainerDefinitionProperty(
                image=f"763104351884.dkr.ecr.{self.region}.amazonaws.com/huggingface-pytorch-inference:2.0.0-transformers4.28.1-cpu-py310-ubuntu20.04",
                environment={
                    "HF_MODEL_ID": "cross-encoder/ms-marco-MiniLM-L-6-v2",
                    "HF_TASK": "text-classification",
                },
            ),
        )

        reranker_config = sagemaker.CfnEndpointConfig(
            self, "RerankerEndpointConfig",
            production_variants=[
                sagemaker.CfnEndpointConfig.ProductionVariantProperty(
                    variant_name="default",
                    model_name=reranker_model.attr_model_name,
                    initial_instance_count=1,
                    instance_type="ml.m5.xlarge",
                    initial_variant_weight=1.0,
                )
            ],
        )

        reranker_endpoint = sagemaker.CfnEndpoint(
            self, "RerankerEndpoint",
            endpoint_config_name=reranker_config.attr_endpoint_config_name,
            endpoint_name="hr-reranker-endpoint",
        )

        # ── Cognito: Authentication ───────────────────────
        user_pool = cognito.UserPool(
            self, "HRBotUserPool",
            user_pool_name="hr-bot-users",
            self_sign_up_enabled=False,
            sign_in_aliases=cognito.SignInAliases(email=True),
            password_policy=cognito.PasswordPolicy(
                min_length=12,
                require_uppercase=True,
                require_digits=True,
                require_symbols=True,
            ),
            mfa=cognito.Mfa.OPTIONAL,
            removal_policy=RemovalPolicy.RETAIN,
        )

        user_pool_client = user_pool.add_client(
            "HRBotClient",
            auth_flows=cognito.AuthFlow(user_password=True, user_srp=True),
            generate_secret=False,
        )

        # ── Secrets Manager ───────────────────────────────
        ats_secret = secretsmanager.Secret(
            self, "ATSSecret",
            secret_name="hr-bot/greenhouse-api",
            description="Greenhouse ATS API credentials",
        )
        calendar_secret = secretsmanager.Secret(
            self, "CalendarSecret",
            secret_name="hr-bot/calendar-api",
            description="Calendar API credentials",
        )

        # ── ECS Fargate: API Server ───────────────────────
        cluster = ecs.Cluster(self, "HRBotCluster", vpc=vpc)

        ecr_repo = ecr.Repository(
            self, "HRBotECR",
            repository_name="hr-recruitment-bot",
            removal_policy=RemovalPolicy.RETAIN,
            lifecycle_rules=[ecr.LifecycleRule(max_image_count=10)],
        )

        task_role = self._create_task_role(
            hr_docs_bucket, memory_table, ats_secret, calendar_secret
        )

        fargate_service = ecs_patterns.ApplicationLoadBalancedFargateService(
            self, "HRBotService",
            cluster=cluster,
            cpu=2048,
            memory_limit_mib=4096,
            desired_count=2,
            task_image_options=ecs_patterns.ApplicationLoadBalancedTaskImageOptions(
                image=ecs.ContainerImage.from_ecr_repository(ecr_repo, tag="latest"),
                container_port=8080,
                task_role=task_role,
                environment={
                    "REDIS_URL": f"rediss://{redis_cluster.attr_primary_end_point_address}:{redis_cluster.attr_primary_end_point_port}",
                    "OPENSEARCH_URL": opensearch_collection.attr_collection_endpoint,
                    "HR_DOCS_BUCKET": hr_docs_bucket.bucket_name,
                    "AWS_REGION": self.region,
                },
                log_driver=ecs.LogDrivers.aws_logs(
                    stream_prefix="hr-bot",
                    log_group=logs.LogGroup(
                        self, "HRBotLogs",
                        log_group_name="/aws/ecs/hr-recruitment-bot",
                        retention=logs.RetentionDays.ONE_MONTH,
                    ),
                ),
            ),
            public_load_balancer=True,
        )

        # Auto-scaling
        scalable_target = fargate_service.service.auto_scale_task_count(max_capacity=10, min_capacity=2)
        scalable_target.scale_on_cpu_utilization("CpuScaling", target_utilization_percent=70)
        scalable_target.scale_on_request_count(
            "RequestScaling",
            requests_per_target=500,
            target_group=fargate_service.target_group,
        )

        # ── CloudWatch Dashboard ──────────────────────────
        dashboard = cloudwatch.Dashboard(self, "HRBotDashboard", dashboard_name="HR-Bot-Production")
        dashboard.add_widgets(
            cloudwatch.GraphWidget(
                title="API Latency (p50/p99)",
                left=[
                    fargate_service.load_balancer.metric_target_response_time(statistic="p50"),
                    fargate_service.load_balancer.metric_target_response_time(statistic="p99"),
                ],
            ),
            cloudwatch.GraphWidget(
                title="Request Count",
                left=[fargate_service.load_balancer.metric_request_count()],
            ),
        )

        # ── Outputs ────────────────────────────────────────
        CfnOutput(self, "APIEndpoint", value=fargate_service.load_balancer.load_balancer_dns_name)
        CfnOutput(self, "UserPoolId", value=user_pool.user_pool_id)
        CfnOutput(self, "UserPoolClientId", value=user_pool_client.user_pool_client_id)
        CfnOutput(self, "ECRRepository", value=ecr_repo.repository_uri)
        CfnOutput(self, "HRDocsBucket", value=hr_docs_bucket.bucket_name)

    def _create_sagemaker_role(self) -> iam.Role:
        role = iam.Role(
            self, "SageMakerRole",
            assumed_by=iam.ServicePrincipal("sagemaker.amazonaws.com"),
        )
        role.add_managed_policy(iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSageMakerFullAccess"))
        return role

    def _create_task_role(self, bucket, table, *secrets) -> iam.Role:
        role = iam.Role(
            self, "ECSTaskRole",
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
        )
        bucket.grant_read(role)
        table.grant_read_write_data(role)
        for secret in secrets:
            secret.grant_read(role)

        # Bedrock access
        role.add_to_policy(iam.PolicyStatement(
            actions=["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"],
            resources=["*"],
        ))
        # OpenSearch Serverless
        role.add_to_policy(iam.PolicyStatement(
            actions=["aoss:APIAccessAll"],
            resources=["*"],
        ))
        # Textract
        role.add_to_policy(iam.PolicyStatement(
            actions=["textract:DetectDocumentText", "textract:AnalyzeDocument"],
            resources=["*"],
        ))
        # SageMaker inference
        role.add_to_policy(iam.PolicyStatement(
            actions=["sagemaker:InvokeEndpoint"],
            resources=["*"],
        ))
        return role


# ── App Entry ────────────────────────────────────────────────
app = cdk.App()
HRBotStack(
    app, "HRRecruitmentBotStack",
    env=cdk.Environment(account=app.node.try_get_context("account"), region="us-east-1"),
)
app.synth()
