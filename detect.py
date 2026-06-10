import warnings
import os
warnings.filterwarnings('ignore')
from ultralytics import RTDETR

# 预测框粗细和颜色修改问题可看<使用说明.md>下方的<YOLOV8源码常见疑问解答小课堂>第六点

MODEL_PATH = os.getenv('MODEL_PATH', 'runs/train/rtdetr_r18_sh17_baseline/weights/best.pt')
SOURCE = os.getenv('SOURCE', '/root/autodl-tmp/datasets/sh17/val_files_autodl.txt')
RUN_NAME = os.getenv('RUN_NAME', 'rtdetr_r18_sh17_baseline')

if __name__ == '__main__':
    model = RTDETR(MODEL_PATH) # select your model.pt path
    model.predict(source=SOURCE,
                  conf=0.25,
                  project='runs/detect',
                  name=RUN_NAME,
                  save=True,
                  # visualize=True # visualize model features maps
                  # line_width=2, # line width of the bounding boxes
                  # show_conf=False, # do not show prediction confidence
                  # show_labels=False, # do not show prediction labels
                  # save_txt=True, # save results as .txt file
                  # save_crop=True, # save cropped images with results
                  )
