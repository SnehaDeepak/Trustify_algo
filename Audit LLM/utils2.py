import glob
import os

def get_existing_output_file(name, label, output_dir = 'joint_opt_outputs', file_type = 'jsonl'):
    pattern = f'{name}_{label}_*.{file_type}'
    pattern = os.path.join(output_dir, pattern)
    print(pattern)
    files = glob.glob(pattern)
    if len(files)>1:
        raise Exception("This type of double file label not supported")
    print(files)
    return files[0]