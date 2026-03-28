import os, signal
import argparse
  
def process(name):
     
    # Ask user for the name of process
    
    try:
         
        # iterating through each instance of the process
        for line in os.popen("ps ax | grep " + name + " | grep -v grep"):
            fields = line.split()
            print("&&&&&&&&&&&&&&&&&&")
            print(fields)
            # extracting Process ID from the output
            pid = fields[0]
             
            # terminating process
            os.kill(int(pid), signal.SIGKILL)
        print("Process Successfully terminated")
         
    except:
        print("Error Encountered while running script")
  
if __name__=='__main__':
    name = "app1"
    process(name)