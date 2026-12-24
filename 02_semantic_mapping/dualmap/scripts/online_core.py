"""DualMap 在线增量语义建图与 ROS 2 语义导航查询接管核心类。

核心改动（基于上游 Eku127/DualMap）：
  1. layout_copy        : 加锁拷贝布局点云，解决并行建图线程与外部查询并发读冲突；
  2. monitor_config_file: 屏蔽上游 YAML 文件轮询入口，由 ROS 服务独占导航指令下发权；
  3. drain_updates      : 导航查询前排空待处理检测帧队列并检查建图线程异常，保证全局地图状态一致；
  4. request_navigation / cancel_navigation: 封装按自然语言文本查询目标对象并触发/取消全局路径规划。
"""
import time
from dualmap.core import Dualmap
from utils.types import GoalMode
import open3d as o3d


class OnlineDualmap(Dualmap):
    def __init__(self,cfg):
        super().__init__(cfg)
        def layout_copy():
            with self.detector.layout_lock:
                return o3d.geometry.PointCloud(self.detector.layout_pointcloud)
        self.detector.get_layout_pointcloud=layout_copy

    def monitor_config_file(self, _path):
        # ROS commands replace the optional YAML command source; no competing writers.
        while not self.stop_thread:
            time.sleep(.1)

    def drain_updates(self, timeout=30.):
        queue=self.detection_results_queue
        deadline=time.monotonic()+timeout
        with queue.all_tasks_done:
            while queue.unfinished_tasks:
                remaining=deadline-time.monotonic()
                if remaining<=0:raise TimeoutError('等待原生建图线程完成超时')
                queue.all_tasks_done.wait(min(remaining,.2))
                if self.mapping_error:raise RuntimeError(self.mapping_error)
        if self.mapping_error:raise RuntimeError(self.mapping_error)
        if self.detector.data_thread and self.detector.data_thread.is_alive():
            self.detector.data_thread.join(timeout)
            if self.detector.data_thread.is_alive():raise TimeoutError('等待布局更新超时')

    def request_navigation(self,text,pose):
        self.drain_updates()
        with self.map_lock:
            if not self.global_map_manager.has_global_map():
                raise ValueError('尚无稳定全局对象；可继续移动扫描后查询，无需结束建图')
            gm=self.global_map_manager
            gm.ignore_global_obj_list=[];gm.global_candidate_score=0.;gm.best_candidate_name=None
            gm.global_candidate_bbox=None;gm.lost_and_found=False
            self.inquiry=text;self.get_goal_mode=GoalMode.INQUIRY
            self.calculate_path=True;self.trigger_find_next=False;self.begin_local_planning=False
            self.curr_global_path=None;self.curr_local_path=None;self.action_path=None
            self.navigation_pose=pose.copy()
            self.update_navigation(self.navigation_pose)

    def cancel_navigation(self):
        with self.map_lock:
            self.calculate_path=False;self.begin_local_planning=False;self.trigger_find_next=False
            self.action_path=None;self.curr_global_path=None;self.curr_local_path=None
            for manager in (self.global_map_manager,self.local_map_manager):
                for obj in getattr(manager,'global_map',[]) + getattr(manager,'local_map',[]):
                    obj.nav_goal=False
