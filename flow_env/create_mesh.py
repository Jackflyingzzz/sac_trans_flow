import argparse
from simulation_base.env import resume_env

def main():


    #parse arguments
    ap = argparse.ArgumentParser()
    ap.add_argument("--distribution_type", type=str, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--second_cylinder_x", type=float, default=0)
    ap.add_argument("--second_cylinder_y", type=float, default=0)
    args = vars(ap.parse_args())


    # create mesh
    resume_env(seed=(args["seed"]), 
               distribution_type=args["distribution_type"], 
               remesh=True, 
               second_cylinder_x=args["second_cylinder_x"],
               second_cylinder_y=args["second_cylinder_y"])()


if __name__ == '__main__':
    main()
    

