import os
import time
import json
import numpy as np
from collections import OrderedDict
from robosuite.wrappers import Wrapper


class CustomObsActWrapper(Wrapper):
    """
    收集 (obs, act) 数据的自定义 Wrapper。
    - 自动读取环境中定义的观测 (env._observables)
    - 以指定频率保存 (obs, act) 
    用于收取数据
    """

    def __init__(self, env, directory, collect_freq=1, flush_freq=200):
        super().__init__(env)
        self.directory = directory
        self.collect_freq = collect_freq
        self.flush_freq = flush_freq

        os.makedirs(directory, exist_ok=True)
        print(f"CustomObsActWrapper: 数据将保存到 {directory}")

        # 内存缓存
        self.obs_list = []
        self.act_list = []
        self.successful = False

        # episode 状态
        self.t = 0
        self.has_interaction = False
        self.ep_directory = None

        self.last_print_time = 0

    # ====== 辅助函数 ======
    def _get_current_obs(self):
        """返回拼接后的 obs 向量"""
        obs_dict = self._get_current_obs_dict()
        if len(obs_dict) == 0:
            return np.array([])
        return np.concatenate([v.flatten() for v in obs_dict.values()])
    
    def _get_current_obs_dict(self):
        """返回完整的 obs dict（带 key: value）"""
        obs_dict = {}
        for name, obs in self.env._observables.items():
            try:
                val = obs.obs
                if val is None or (isinstance(val, np.ndarray) and val.size == 0):
                    val = obs._sensor({})
                if val is not None:
                    obs_dict[name] = np.array(val)
            except Exception as e:
                print(f"[Warning] 观测 {name} 读取失败: {e}")
        return obs_dict



    def _on_first_interaction(self):
        """初始化 episode 存储路径"""
        self.has_interaction = True
        t1, t2 = str(time.time()).split(".")
        self.ep_directory = os.path.join(self.directory, f"ep_{t1}_{t2}")
        os.makedirs(self.ep_directory, exist_ok=True)
        print(f"[CustomObsActWrapper] 创建 episode 文件夹: {self.ep_directory}")

        # 保存模型 xml
        xml_path = os.path.join(self.ep_directory, "model.xml")
        with open(xml_path, "w") as f:
            f.write(self.env.sim.model.get_xml())

        # 保存 meta
        ep_meta_path = os.path.join(self.ep_directory, "ep_meta.json")
        with open(ep_meta_path, "w") as f:
            json.dump(self.env.get_ep_meta(), f)

    def _flush(self):
        """将缓存的 (obs, act) 数据写入磁盘"""
        if len(self.obs_list) == 0:
            return
        t1, t2 = str(time.time()).split(".")
        file_path = os.path.join(self.ep_directory, f"obsact_{t1}_{t2}.npz")
        np.savez(
            file_path,
            obs=np.array(self.obs_list, dtype=object),
            act=np.array(self.act_list, dtype=object),
            successful=self.successful,
        )
        print(f"[Flush] 已保存 {len(self.obs_list)} 步到 {file_path}")
        self.obs_list.clear()
        self.act_list.clear()

    # ====== 核心重载 ======
    def reset(self):
        ret = super().reset()
        self.t = 0
        self.has_interaction = False
        self.obs_list = []
        self.act_list = []
        self.successful = False
        return ret

    def step(self, action, verbose=True):
        ret = super().step(action)
        self.t += 1

        if not self.has_interaction:
            self._on_first_interaction()
        
        # 获取观测
        obs_dict = self._get_current_obs_dict()
        obs_vec = np.concatenate([v.flatten() for v in obs_dict.values()]) if obs_dict else np.array([])

        # 按频率采样 (obs, act)
        if self.t % self.collect_freq == 0:
            obs_vec = self._get_current_obs()
            self.obs_list.append(obs_vec)
            self.act_list.append(np.array(action))
        
        # 每 1Hz 打印一次 obs / act 信息
        now = time.time()
        if verbose is True:
            if now - self.last_print_time >= 1.0:
                self.last_print_time = now
                print("=" * 50)
                print(f"[t = {self.t}] 当前观测与动作信息:")
                for k, v in obs_dict.items():
                    print(f"  obs[{k}] shape={v.shape}, data={np.round(v, 3)}")
                print(f"  act: {np.round(action, 3)}")
                print("=" * 50)

        # 成功检测
        if hasattr(self.env, "_check_success") and self.env._check_success():
            self.successful = True

        # 定期写盘
        if self.t % self.flush_freq == 0:
            self._flush()

        return ret

    def close(self):
        if self.has_interaction:
            self._flush()
        self.env.close()

