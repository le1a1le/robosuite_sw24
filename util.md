 tail -n 50  -f  文件名  实时查看日志的末尾

 1. 查看当前conda下已安装环境
conda info --envs

新建环境
conda create --name myenv python==3.8

删除环境
conda remove -n xxxxx(名字) --all


2. 切换到另一环境可以使用
conda activate env_name
source activate grcnn

3. 想要返回base环境，可使用
conda deactivate

4 查看已安装的工具包
conda list					
5 安装需要的工具包，numpy 换成你需要的工具包即可，在包后面加上版本号可以安装相应版本的工具
conda install numpy			
6 卸载工具包
conda uninstall 工具包名		

关闭终端前带有（base）
conda config --set auto_activate_base False

sftp操作：
登录：sftp zhongyongle@211.86.155.209

本地上传文件到服务器：
put /home/user/test.txt /test/test_upload.txt

下载文件到本地：
get /test/test.txt ~/Downloads/download.txt
退出会话：exit
	

pip install 包名 -i https://pypi.tuna.tsinghua.edu.cn/simple

后台运行代码：nohup python3 train.py > training.log 2>&1 &
		nohup python3 your_script.py &
查看后台进程：ps | grep python
结束进程： kill -9 进程ID

取消代理：
unset FTP_PROXY
unset HTTPS_PROXY
unset HTTP_PROXY


查看CPU/GPU占用
watch -n 1 nvidia-smi   //每秒更新一次
htop                     //查看cpu占用

进入指定容器
docker exec -it 2d691714ed05 /bin/bash

wandb API:
fd8bc0ff24e667e21c9b3d40b155d7ce2f78c12c

--master_port=0
  CUDA_VISIBLE_DEVICES=0,1  torchrun --nproc_per_node=2  robosuite/src_BC/train/bc_ddp.py   task=bimanual_peg_hole observation_type=image   data.environment=sim data.demo_source=teleop data.randomness=low data.demo_outcome=success control.controller=osc control.control_mode=delta   data.data_paths_override='[osc/sim/bimanual_peg_hole/teleop/low/success.zarr]' 

 python  robosuite/src_BC/train/bc_robosuite.py   task=bimanual_peg_hole observation_type=state   data.environment=sim data.demo_source=teleop data.randomness=low data.demo_outcome=success control.controller=osc control.control_mode=delta   data.data_paths_override='[osc/sim/bimanual_peg_hole/teleop/low/success.zarr]'


tmux:
1、创建新会话： 
 (   
  LD_LIBRARY_PATH_BACKUP=$LD_LIBRARY_PATH 
   unset LD_LIBRARY_PATH
   tmux new -s mytmux )
2、tmux ls 查看所有
3、 tmux attach -t mytmux 重新连接
4、exit 关闭  tmux kill-session -t mytmux 杀死



git:
1、看远程分支 git remote -v
2 拉长超时、调大 buffer 后再推
git config --global http.postBuffer 524288000
git config --global http.lowSpeedLimit 0
git config --global http.lowSpeedTime 999999
git push -u origin main

3、 本地修改--> git add --> 暂存区 --> git commit --> 本地仓库  --> git push --> 远程仓库
4、具体操作流程：
  # 先看改了哪些文件
  git status
  # 或一次性添加所有修改
  git add .
  # 在本地做一次提交，并写说明
  git commit -m "修复了 XXX 问题"
  # 第一次推这个分支时，建立跟踪关系
  git push -u origin main    后续简写: git push