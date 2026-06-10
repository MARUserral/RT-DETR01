import warnings
warnings.filterwarnings('ignore')
import os
from pathlib import Path
from ultralytics import RTDETR
from metrics_summary import save_detection_summary

# 精度小数点保留位数修改问题可看<使用说明.md>下方的<YOLOV8源码常见疑问解答小课堂>第五点
# 最终论文的参数量和计算量统一以这个脚本运行出来的为准

# 现版本中保存模型会比之前的大一倍，原因是因为之前保存模型的格式是fp16，但是fp16可能会导致部分模型在训练中精度正常
# 但是在val.py的时候精度为0，所以统一改成fp32，原则上没影响，只是存储的位数变多了。

DATA_CONFIG = os.getenv('DATA_CONFIG', 'dataset/sh17_autodl.yaml')
MODEL_PATH = os.getenv('MODEL_PATH', 'runs/train/rtdetr_r18_sh17_baseline/weights/best.pt')
SPLIT = os.getenv('SPLIT', 'val')
BATCH = int(os.getenv('BATCH', '4'))
RUN_NAME = os.getenv('RUN_NAME', Path(MODEL_PATH).parents[1].name if len(Path(MODEL_PATH).parents) > 1 else 'exp')

if __name__ == '__main__':
    model_path = MODEL_PATH
    model = RTDETR(model_path) # 选择训练好的权重路径
    result = model.val(data=DATA_CONFIG,
                      split=SPLIT, # split可以选择train、val、test 根据自己的数据集情况来选择.
                      imgsz=640,
                      batch=BATCH,
                    #   save_json=True, # if you need to cal coco metrice
                      project='runs/val',
                      name=RUN_NAME,
                      )
    save_detection_summary(model, result, model_path, result.save_dir)
