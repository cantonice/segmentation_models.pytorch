import os
import logging
import datetime
import subprocess
import torchvision.utils as vutils
from segmentation_models_pytorch.utils import hooks


class LogSaver():
    def __init__(self, run_dir:str, base_name:str="base", diy_name:str | None = None):
        self.run_dir = run_dir
        self.base_name = base_name
        self.diy_name = diy_name

    def get_log_dir(self):
        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        if self.diy_name:
            run_name = f"{self.diy_name}_{timestamp}"
        else:
            run_name = f"{self.base_name}_{timestamp}"   

        log_dir = os.path.join(self.run_dir, run_name)

        return log_dir
        
    def setup_logging(self, log_dir):
        """
        配置日志系统，将日志同时输出到文件和控制台。

        该函数会在指定目录下创建日志文件（train.log）
        并清空 root logger 中已有的 handler，避免日志重复输出。
        日志级别为 INFO，使用统一的时间戳格式。

        参数:
            run_dir (str): 日志文件保存的目录路径，不存在时会自动创建。

        返回:
            logging.Logger: 当前模块对应的 Logger 对象，用于记录日志。
        """
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(os.path.join(log_dir, "checkpoints"), exist_ok=True)

        # Clear any existing handlers to avoid duplicates
        root_logger = logging.getLogger()
        if root_logger.handlers:
            root_logger.handlers = []

        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(os.path.join(log_dir, "train.log")),
                logging.StreamHandler()
            ]
        )
        return logging.getLogger(__name__)
    
def log_feature_maps(writer, epoch_id):
    """Logs captured feature maps to TensorBoard."""
    for name, act in hooks.activation.items():
        feature_maps = act[0] # Take first image in batch
        num_channels = feature_maps.size(0)
        display_channels = min(num_channels, 16)
        features_to_show = feature_maps[:display_channels].unsqueeze(1)
        
        # Normalize 0-1
        min_v = features_to_show.min(dim=2, keepdim=True)[0].min(dim=3, keepdim=True)[0]
        max_v = features_to_show.max(dim=2, keepdim=True)[0].max(dim=3, keepdim=True)[0]
        features_to_show = (features_to_show - min_v) / (max_v - min_v + 1e-8)
        
        grid = vutils.make_grid(features_to_show, nrow=4, padding=2, normalize=False)
        writer.add_image(f"FeatureMaps/{name}", grid, global_step=epoch_id)
    
def get_git_commit_hash():
    """Returns the current git commit hash if available."""
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], stderr=subprocess.DEVNULL).strip().decode('utf-8')
    except:
        return "Unknown (Git not found or not a repo)"

