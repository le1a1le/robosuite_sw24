import threading
import multiprocessing
import psutil
import time

from real_world_transforms import RealWorldTransforms
from teleop_server import TeleopServer
from bimanual_flexiv_server import BimanualFlexivServer
from robosuite_server import RoboSuiteServer
import hydra
from omegaconf import DictConfig
from loguru import logger



# Set the CPU affinity to the last 3 cores to avoid conflict with the main process
# get the total number of cores
total_cores = psutil.cpu_count()
# assign the last 4 cores to the server
num_cores_to_bind = 8


# calculate the start core
cores_to_bind = set(range(total_cores - num_cores_to_bind, total_cores))
# set the CPU affinity

@hydra.main(
    config_path="reactive_diffusion_policy/config", config_name="real_world_env", version_base="1.3"
)
def main(cfg: DictConfig):
    # create robot server
    robot_name = cfg.task.robot_server.get("robot_name", "flexiv-rizon")
    if robot_name == "robosuite":
        robot_server = RoboSuiteServer(**cfg.task.robot_server)
    else:
        raise ValueError(f"Unknown robot name: {robot_name}")

    robot_server_thread = threading.Thread(target=robot_server.run, daemon=True)
    # start the robot server
    robot_server_thread.start()
    # wait for the robot server to start
    time.sleep(1)

    # create teleop server
    transforms = RealWorldTransforms(option=cfg.task.transforms)    
    teleop_server = TeleopServer(robot_server_ip=cfg.task.robot_server.host_ip,
                                 robot_server_port=cfg.task.robot_server.port,
                                 transforms=transforms,
                                 **cfg.task.teleop_server)
    teleop_process = multiprocessing.Process(target=teleop_server.run)
    logger.debug("Teleop server Intialized!")

   
    try: 
        teleop_process.start()
        robot_server_thread.join()
    except KeyboardInterrupt:
        teleop_process.terminate() 
    finally:
        # Wait for the process and thread to finish
        teleop_process.join()
        logger.info("Teleop server process finished")


if __name__ == "__main__":
    main()