

from utils2 import get_existing_output_file
from args_utils import parse_args
from analyze_results import analyze_text

def plot_results(args):
    infile = f'data/{args.filename}'
    output_filename = get_existing_output_file(infile, args.label, output_dir = 'reverse_outputs')
    analyze_text(output_filename)
    
    
if __name__ == '__main__':
    args = parse_args()
    plot_results(args)
    