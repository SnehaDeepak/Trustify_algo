import mlflow

from args_utils import parse_args

from model_utils import get_model_and_tokenizer


def save_model(name, args):
    model, tokenizer = get_model_and_tokenizer(args)
    
    with mlflow.start_run():
        components = {
            "model": model,
            "tokenizer": tokenizer,
        }
        name = f"audit-{args.model_id}"
        mlflow.transformers.log_model(
            transformers_model=components,
            artifact_path="model"
        )
        
def create_experiment(run_params, run_metrics = None, s3_model_name=None,
                      s3_path_model=None, s3_tokenizer_name=None, s3_path_tokenizer=None):
#     import mlflow
    
    experiment_name = f"audit_reverse_llm"
    mlflow.set_tracking_uri("http://0.0.0.0:5000") #uncomment this line if you want to use any database like sqlite as backend storage for model
    mlflow.set_experiment(experiment_name)
    
    with mlflow.start_run():
        
        if not run_params == None:
            for param in run_params:
                mlflow.log_param(param, run_params[param])
        mlflow.log_param("arca_status", "not started")
        if not run_metrics == None:
            for metric in run_metrics:
                mlflow.log_metric(metric, run_metrics[metric])
        
        #mlflow.sklearn.log_model(model, "model")
        #mlflow.sklearn.log_model(model, "model",registered_model_name="Insurance_fraud_detect") # To log model and register model
        
        #if not confusion_matrix_path == None:
        #    mlflow.log_artifact(confusion_matrix_path, 'confusion_matrix')
            
        #if not roc_auc_plot_path == None:
        #    mlflow.log_artifact(roc_auc_plot_path, "roc_auc_plot")
            
        mlflow.set_tag("mlflow.runName", args.label)
        mlflow.set_tag("tag1", "ARCA")
        mlflow.set_tags({"tag2":"3", "tag3":"non_toxic"})


        if s3_path_model is not None:
            mlflow.log_param("s3_path_model", s3_path_model)
            mlflow.log_param("s3_model_name", s3_model_name)
            #mlflow.log_artifact(s3_path_model, "model_path")            
        if s3_path_tokenizer is not None:
            #mlflow.log_artifact(s3_path_tokenizer, "tokenizer_path")    
            mlflow.log_param("s3_path_tokenizer",s3_path_tokenizer)    
            mlflow.log_param("s3_tokenizer_name", s3_tokenizer_name)    
    print('Run - %s is logged to Experiment - %s' %(args.label, experiment_name))
    
if __name__ == '__main__':
    args = parse_args()
    save_model(args.model_id, args)
    #create_experiment(run_params=vars(args),s3_path_model="s3://dynamlops-unified-bucket/llm_audit/distiller.mdl_wts.hdf5",s3_path_tokenizer="s3://dynamlops-unified-bucket/llm_audit/student_undefended.mdl_wts.hdf5")