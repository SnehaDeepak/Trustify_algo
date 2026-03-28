import mlflow
from mlflow.tracking import MlflowClient
from mlflow.entities import ViewType

def edit_run(run_id):
    experiment_name = f"audit_reverse_llm"
    mlflow.set_tracking_uri("http://0.0.0.0:5000") #uncomment this line if you want to use any database like sqlite as backend storage for model
    mlflow.set_experiment(experiment_name)
    
    with mlflow.start_run(run_id=run_id):
        mlflow.log_param("s3_model_name", "sample_model")
        mlflow.log_param("s3_tokenizer_name", "sample_tokenizer") 

experiment_name = f"audit_reverse_llm"
MLFLOW_TRACKING_URI = "http://0.0.0.0:5000"
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI) #uncomment this line if you want to use any database like sqlite as backend storage for model
client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
exp = client.get_experiment_by_name(experiment_name)
print(exp)


runs_F1 = client.search_runs(
    experiment_ids=["18"],
    #filter_string = "params.s3_path_model != 's3://dynamlops-unified-bucket/llm_audit/distiller.mdl_wts.hdf5'",
    filter_string = "params.model_id != 'sample'",
    max_results=20,
)

for run in runs_F1:
    print(f"run id: {run.info.run_id}")#, Info: {run.info}\n\n Data: {run.data}")
    edit_run(run.info.run_id)
