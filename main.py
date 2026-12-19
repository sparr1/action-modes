import random, time, argparse, json, os, shutil, math

import numpy as np

import gymnasium as gym
# from RL.alg import *
#from RL.baselines import Baseline, TrajectoryLoggerCallback
from utils.core import *
from utils.stats import handle_trial
from utils.utils import datetime_stamp
from log import TrainingLogger
#from modes.tasks import *
# from domains.AntPlane import *
# from domains.mpqdn_goal_domain import *
# from domains.mpqdn_platform_domain import *
# from domains.mpqdn_wrappers import *
# import gymnasium_goal
# import gymnasium_platform

# from utils.utils import *

def build_domain(run_params, env_params=None):
    """Build the physical environment once. A schedule wraps the completed wrapper stack."""
    params = dict(env_params or {})
    blocks = run_params.get("blocks")
    wrappers = list(run_params.get("env_wrappers", ()))
    if "env_wrapper" in run_params:
        wrappers.append(run_params["env_wrapper"])
    if blocks is not None:
        from modes.blocks import TaskBlocks, block_horizon
        if any(wrapper.get("name", "").split(":")[-1] == "Subtask" for wrapper in wrappers):
            raise ValueError("Put the Subtask task specifications in blocks.modes and keep the physical env wrappers")
        params["max_episode_steps"] = block_horizon(blocks["lengths"])

    env = gym.make(run_params["env"], **params)
    try:
        for wrapper in wrappers:
            name = wrapper.get("name", "")
            if name.split(":")[-1] not in SUPPORTED_WRAPPERS:
                raise ValueError(f"Unsupported environment wrapper {name!r}")
            env = setup_wrapper(env, name, wrapper["wrapper_params"])
        if blocks is not None:
            env = TaskBlocks(env, **blocks)
        return env
    except Exception:
        env.close()
        raise


def main():
    parser = argparse.ArgumentParser(description="action mode learning experiments")
    parser.add_argument('-r', '--run', help='config file for a run', required=True,)
    parser.add_argument('--alg-dir', help='location of alg configs', default = os.path.join("configs","algs", ""))
    parser.add_argument('--log-dir', help='desired location for logging', default = os.path.join(".","logs", ""))
    parser.add_argument('--num-runs', help='number of consecutive trials to run', default = -1, type = int)
    parser.add_argument('--alg-index', help='which algorithm to start running first',default = 0, type=int)
    parser.add_argument('--trial-index', help='which trial index to start from', default = 0, type = int)
    args = vars(parser.parse_args())
    print(args)
    config, alg_dir, log_dir, num_runs, alg_ind, trial_ind = args['run'], args['alg_dir'], args['log_dir'], args['num_runs'], args['alg_index'], args['trial_index']


    with open(config) as f:
        experiment_params = json.load(f)
        experiment_name = config.split('/')[-1][:-5] #cut out everything before the / and the extension .json
    # print(experiment_params)

    #TODO: make a default configuration so I can cut all this code!
    if "logs" in experiment_params:
        log_setting = experiment_params["logs"]
    else:
        log_setting = "warn" #just manually enforcing an annoying default because I love my users and I don't want them deleting their logs or causing clutter by default :)

    if "save_trials" in experiment_params:
        save_trials_setting = experiment_params["save_trials"]
    else:
        save_trials_setting = "first"

    if "log_info" in experiment_params:
        log_info_setting = experiment_params["log_info"]
    else:
        log_info_setting = True #backwards compatibility

    if "log_type" in experiment_params:
        log_type_setting = experiment_params["log_type"]
    else:
        log_type_setting = "detailed" #backwards compatibility

    if "checkpoint_every" in experiment_params:
        checkpoint_every = experiment_params["checkpoint_every"]
    else:
        checkpoint_every = None #unfortunately, this is the backwards compatible default!

    #there are three save settings: save_num---which denotes the number of model saves during a trial,
    #save_strat---which denotes the behavior within a trial as to which saves (out of the total save_num) are kept around: do we keep none, all, last, or best?
    #and save_trials---which denotes the saving behavior across trials: none, first, all, or best?
    #TODO: implement save_num and save_strat. for now we will just save after the end of the trial, and worry about save_trial behavior.

    num_algs = len(experiment_params["configs"])
    runtime_params = [dict() for _ in range(num_algs)]
    print("Experiment testing")
    for i, alg_config in enumerate(experiment_params["configs"]):
        print("---------")
        print(alg_config)
        runtime_params[i]["name"] = alg_config
        print("verifying config exists and is proper:")
        with open(os.path.join(alg_dir,alg_config+".json")) as f:
            run_default_params = json.load(f)
        runtime_params[i].update(run_default_params.copy())
        print("config found. Replacing settings based on experiment configs.")
        if "blocks" in experiment_params:
            runtime_params[i]["blocks"] = experiment_params["blocks"]
        for override_key, override_value in experiment_params.get("overrides_alg", {}).items():
            if override_key in run_default_params:
                print("setting of",override_key,"currently at",run_default_params[override_key], "overriden to", override_value,".")
            else:
                print("override key of", override_key, "not found in run params, setting it to value", override_value, "anyway.")
            runtime_params[i][override_key] = override_value
        print("full runtime alg configuration settings:")
        print(runtime_params[i])
        print("----------")

    # seed = experiment_params["seed"]

    if log_setting != "none":
        skip = False
        experiment_log_dir = os.path.join(log_dir, f'{experiment_name}', '')
        if log_setting == "warn":
            if os.path.exists(experiment_log_dir):
                print("WARNING: experiment has been run before. Check the files, and delete or change setting from \'warn\'.")
                quit()
        elif log_setting == "overwrite":
            if(os.path.exists(experiment_log_dir)):
                shutil.rmtree(experiment_log_dir) #delete the old experiment! be careful with this setting. 
            skip = False
        elif log_setting =="timestamp":
            experiment_log_dir=os.path.join(experiment_log_dir[:-1]+'_'+datetime_stamp(),"") #is there a way to do this with os path?
            skip = False
        elif log_setting == "overwrite-safe":
            print("this run started at", datetime_stamp())
            if os.path.exists(experiment_log_dir):
                print("Experiment folder already exists. Trials will only proceed if not run before.")
                skip = True
            else:
                skip = False
        if not skip:
            os.makedirs(experiment_log_dir)
            with open(experiment_log_dir+"settings.json", "w") as f:
                json.dump(experiment_params, f, indent=2) #put the experiment json params next to the data which resulted from a run with those parameters
        else:
            try: 
                with open(experiment_log_dir+"settings.json", "r") as f:
                    existing_settings = json.load(f)
                    print("Found existing settings:", existing_settings)
            except:
                print("WARNING: experiment folder existed, but there was an issue reading the settings file. Proceeding with caution under the current settings.")
                

        if save_trials_setting is not None or checkpoint_every:
            model_save_dir = os.path.join(experiment_log_dir, "models", "")
            if not os.path.exists(model_save_dir):
                os.mkdir(model_save_dir)

        if log_setting not in SUPPORTED_LOG_SETTINGS:
            raise Exception("unsupported logging setting. Try none, overwrite, warn, or timestamp.")
        training_logger = TrainingLogger(log_info=log_info_setting, log_type = log_type_setting)
    
    ran_so_far = 0

    for i, run_params in enumerate(runtime_params, start = alg_ind):
        alg_config = run_params["name"]
        print(run_params)
        
        random.seed(run_params['seed']) #is it really correct to do this in the loop with the outer experiment seed?
        np.random.seed(run_params['seed'])
        domain = build_domain(run_params, experiment_params.get("env_params"))
        alg_params = run_params["alg_params"]
        if run_params.get("blocks") is not None and run_params["alg"].startswith("baselines/"):
            alg_params = dict(alg_params)
            if "device" in run_params:
                alg_params.setdefault("device", run_params["device"])
            if run_params.get("start_from"):
                alg_params["start_from"] = run_params["start_from"]

        alg_name = run_params["alg"]
        
        if save_trials_setting == "best": #this won't take into account old saved models if you're running "best".
            best_trial = -1
            best_score = -math.inf

        for t in range(trial_ind, experiment_params["trials"]):
            print()
            if ran_so_far == num_runs:
                print("completed running", num_runs, "trials!")
                quit()
            trial_params = alg_params
            trial_settings = run_params
            if run_params.get("blocks") is not None:
                base_seed = alg_params.get("seed", run_params["seed"])
                trial_seed = None if base_seed is None else base_seed + t
                random.seed(trial_seed)
                np.random.seed(trial_seed)
                domain.seed_next_reset(trial_seed)
                trial_settings = dict(run_params, trial_seed=trial_seed)
                if run_params["alg"].startswith("baselines/"):
                    trial_params = dict(alg_params, seed=trial_seed)
            model, baseline, alg_name = initialize_alg(run_params["alg"], trial_params, domain)
            print(alg_name, "initialized.")
           
            if log_setting == "none":
                model.learn(total_timesteps=run_params["total_steps"]) #simply don't log anything
            else:
                trial_log_dir = experiment_log_dir + f'{alg_config}_{t}'
                if os.path.exists(trial_log_dir):
                    print("WARNING: trial log dir already existed!")
                    if log_setting == "overwrite-safe":
                        print("quitting, as to continue would risk an overwrite.")
                        quit()
                else:
                    os.mkdir(trial_log_dir)
                with open(os.path.join(trial_log_dir,"alg_settings.json"), "w") as f:
                    json.dump(trial_settings, f, indent=2)
                training_logger.reset()
                training_logger.set_log_dir(trial_log_dir)
                model.set_logger(training_logger)
                if checkpoint_every and baseline: #for now, we are only supporting checkpointing the baselines...
                    model.set_checkpointing(save_freq=checkpoint_every, save_path=model_save_dir, name_prefix=f'model:{alg_config}_{t}')
                model.learn(total_timesteps=run_params["total_steps"])

                if t == 0 and save_trials_setting == "first":
                    model.save(model_save_dir,f'model:{alg_config}_{t}')
                elif save_trials_setting == "all":
                    model.save(model_save_dir,f'model:{alg_config}_{t}')
                elif save_trials_setting == "best":
                    _ , trial_contents = handle_trial(trial_log_dir)
                    rewards = trial_contents["rewards"]
                    score = np.average(rewards) #take a simple average over the whole trial!
                    old_best_score = best_score
                    old_best_trial = best_trial
                    best_score = best_score if score < best_score else score
                    if best_score != old_best_score:
                        model.save(model_save_dir, f'model:{alg_config}_{t}') #save the new model
                        old_model_filename = os.path.join(model_save_dir,f'model:{alg_config}_{old_best_trial}*')
                        os.system(f'rm -f {old_model_filename}') #delete the old saved model (but only after the new one is saved)
                        best_trial = t
                        
                    with open(os.path.join(model_save_dir,"scores.txt"), "a") as f:
                        f.write(f'{alg_config}_{t}'+ ":" + str(score) + '\n')
                    
                    # with open(best_trial_score,"r") as f:
                    #     old_best_score = int(f.read())
                    #TODO: finish best trial score implementation
            ran_so_far += 1

                # print("training count", callback.training_count)
                # print("episode count", callback.episode_count)
                # print("rollout count", callback.rollout_count)
                # print("n_calls", callback.n_calls)
                # print("num_timesteps", callback.num_timesteps)
        domain.close()

if __name__ == '__main__':
   main()
