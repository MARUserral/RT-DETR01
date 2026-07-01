import os
import warnings
from pathlib import Path
# os.environ["CUDA_VISIBLE_DEVICES"]="-1"    # 代表用cpu训练 不推荐！没意义！ 而且有些模块不能在cpu上跑
# os.environ["CUDA_VISIBLE_DEVICES"]="0"     # 代表用第一张卡进行训练  0：第一张卡 1：第二张卡
# 多卡训练参考<使用教程.md>下方常见错误和解决方案
warnings.filterwarnings('ignore')
from ultralytics import RTDETR, YOLO
from metrics_summary import save_detection_summary

# 深度学习炼丹必备必看必须知道的小技巧！https://www.bilibili.com/video/BV1q3SZYsExc/
# 整合多个创新点的B站视频链接:
# 1. [YOLOV8-不会把多个改进整合到一个yaml配置文件里面？那来看看这个吧！从简到难手把手带你整合三个yaml](https://www.bilibili.com/video/BV15H4y1Y7a2/)
# 2. [细谈目标检测中的小目标检测头和大目标检测检测头，并教懂你怎么加微小目标、极大目标检测头！](https://www.bilibili.com/video/BV1jkDWYFEwx/)
# 3. [不会看YOLO的模型yaml配置文件？那你还怎么整合多个配置文件！](https://www.bilibili.com/video/BV1oiBRYnEEw/)
# 4. [不会把多个创新点整合到一个yaml配置文件里面？那来看看这个吧！手把手来你整合创新点！](https://www.bilibili.com/video/BV1DUBRYGE3b/)
# 更多问题解答请看使用说明.md下方<常见疑问>

# 现版本中保存模型会比之前的大一倍，原因是因为之前保存模型的格式是fp16，但是fp16可能会导致部分模型在训练中精度正常
# 但是在val.py的时候精度为0，所以统一改成fp32，原则上没影响，只是存储的位数变多了。

MODEL_TYPE = os.getenv('MODEL_TYPE', 'rtdetr').lower()
IS_YOLO = MODEL_TYPE in ('yolo', 'yolov8')
DEFAULT_MODEL_CONFIG = 'yolov5su.pt' if IS_YOLO else 'ultralytics/cfg/models/rt-detr/rtdetr-AIFI-HiLo.yaml'
DEFAULT_RUN_NAME = 'yolov5s_sfchd_b16_100e' if IS_YOLO else 'rtdetr_aifi_hilo_cbhe_vfl_sfchd_b16_100e'

MODEL_CONFIG = os.getenv('MODEL_CONFIG', DEFAULT_MODEL_CONFIG)
DATA_CONFIG = os.getenv('DATA_CONFIG', 'dataset/sfchd_autodl.yaml')
PRETRAIN_WEIGHT = os.getenv('PRETRAIN_WEIGHT', '' if IS_YOLO else 'weights/rtdetr-r18.pt')
RUN_NAME = os.getenv('RUN_NAME', DEFAULT_RUN_NAME)
EPOCHS = int(os.getenv('EPOCHS', '100'))  # 跑通后可用 EPOCHS=100 或 EPOCHS=300 正式训练
BATCH = int(os.getenv('BATCH', '16'))
WORKERS = int(os.getenv('WORKERS', '8'))
DEVICE = os.getenv('DEVICE', '0')
FINAL_EVAL = os.getenv('FINAL_EVAL', '1') == '1'
VAL_SPLIT = os.getenv('VAL_SPLIT', 'val')
CBHE_LOSS = os.getenv('CBHE_LOSS', '1')
CBHE_CLASS_COUNTS = os.getenv('CBHE_CLASS_COUNTS', '13528,11378,626,11781,961,896,1053')
CBHE_BETA = os.getenv('CBHE_BETA', '0.9999')
CBHE_MIN_WEIGHT = os.getenv('CBHE_MIN_WEIGHT', '0.8')
CBHE_MAX_WEIGHT = os.getenv('CBHE_MAX_WEIGHT', '1.4')
CBHE_HARD_GAMMA = os.getenv('CBHE_HARD_GAMMA', '0.15')
CBHE_QUALITY_POWER = os.getenv('CBHE_QUALITY_POWER', '0.5')


def build_model(model_path):
    if MODEL_TYPE in ('yolo', 'yolov8'):
        return YOLO(model_path)
    if MODEL_TYPE in ('rtdetr', 'rt-detr'):
        return RTDETR(model_path)
    raise ValueError(f'Unsupported MODEL_TYPE={MODEL_TYPE}. Use yolo or rtdetr.')


if __name__ == '__main__':
    print(f'Model type: {MODEL_TYPE}')
    print(f'Model config: {MODEL_CONFIG}')
    print(f'Data config: {DATA_CONFIG}')
    print(f'Run name: {RUN_NAME}, epochs: {EPOCHS}, batch: {BATCH}, workers: {WORKERS}, device: {DEVICE}')
    if MODEL_TYPE in ('rtdetr', 'rt-detr'):
        print(f'CBHE loss: {CBHE_LOSS}')
        print(f'CBHE counts: {CBHE_CLASS_COUNTS}, beta: {CBHE_BETA}, weight range: '
              f'[{CBHE_MIN_WEIGHT}, {CBHE_MAX_WEIGHT}], hard gamma: {CBHE_HARD_GAMMA}, '
              f'quality power: {CBHE_QUALITY_POWER}')
    else:
        print('CBHE loss is only used by the RT-DETR custom loss path; YOLOv5s uses the standard YOLO loss.')

    model = build_model(MODEL_CONFIG)
    if PRETRAIN_WEIGHT:
        if not os.path.exists(PRETRAIN_WEIGHT):
            raise FileNotFoundError(f'PRETRAIN_WEIGHT does not exist: {PRETRAIN_WEIGHT}')
        print(f'Loading pretrain weights from {PRETRAIN_WEIGHT}')
        model.load(PRETRAIN_WEIGHT)
    model.train(data=DATA_CONFIG,
                cache=False,
                imgsz=640,
                epochs=EPOCHS,
                batch=BATCH, # batchsize 不建议乱动，一般来说4的效果都是最好的，越大的batch效果会很差(经验之谈)
                workers=WORKERS, # Windows下出现莫名其妙卡主的情况可以尝试把workers设置为0
                device=DEVICE, # 指定显卡和多卡训练参考<使用教程.md>下方常见错误和解决方案
                # resume='', # last.pt path
                patience=0, # 设置0代表不早提供，设置30代表精度持续30epoch没有比之前最高的高就早停
                project='runs/train',
                name=RUN_NAME,
                )

    if FINAL_EVAL:
        train_save_dir = Path(getattr(model.trainer, 'save_dir', Path('runs') / 'train' / RUN_NAME))
        model_path = train_save_dir / 'weights' / 'best.pt'
        if not os.path.exists(model_path):
            model_path = train_save_dir / 'weights' / 'last.pt'
        print(f'Running final quantitative evaluation with {model_path}...')
        eval_model = build_model(str(model_path))
        result = eval_model.val(data=DATA_CONFIG,
                                split=VAL_SPLIT,
                                imgsz=640,
                                batch=BATCH,
                                project='runs/val',
                                name=RUN_NAME)
        save_detection_summary(eval_model, result, str(model_path), result.save_dir)
