import csv
import os
from pathlib import Path

import numpy as np
from prettytable import PrettyTable

from ultralytics.utils.torch_utils import model_info


def get_weight_size(path):
    stats = os.stat(path)
    return f'{stats.st_size / 1024 / 1024:.1f}'


def build_detection_tables(model, result, model_path):
    length = result.box.p.size
    model_names = list(result.names.values())
    preprocess_time_per_image = result.speed['preprocess']
    inference_time_per_image = result.speed['inference']
    postprocess_time_per_image = result.speed['postprocess']
    all_time_per_image = preprocess_time_per_image + inference_time_per_image + postprocess_time_per_image

    n_l, n_p, n_g, flops = model_info(model.model)

    model_info_table = PrettyTable()
    model_info_table.title = 'Model Info'
    model_info_table.field_names = [
        'GFLOPs',
        'Parameters',
        'Preprocess/Image',
        'Inference/Image',
        'Postprocess/Image',
        'FPS(Total)',
        'FPS(Inference)',
        'Model File Size',
    ]
    model_info_table.add_row([
        f'{flops:.1f}',
        f'{n_p:,}',
        f'{preprocess_time_per_image / 1000:.6f}s',
        f'{inference_time_per_image / 1000:.6f}s',
        f'{postprocess_time_per_image / 1000:.6f}s',
        f'{1000 / all_time_per_image:.2f}',
        f'{1000 / inference_time_per_image:.2f}',
        f'{get_weight_size(model_path)}MB',
    ])

    model_metrics_table = PrettyTable()
    model_metrics_table.title = 'Model Metrics'
    model_metrics_table.field_names = ['Class Name', 'Precision', 'Recall', 'F1-Score', 'mAP50', 'mAP75', 'mAP50-95']
    rows = []

    for idx in range(length):
        map75 = result.box.all_ap[idx, 5] if len(result.box.all_ap) else 0.0
        row = {
            'scope': 'class',
            'class_name': model_names[idx],
            'precision': result.box.p[idx],
            'recall': result.box.r[idx],
            'f1_score': result.box.f1[idx],
            'map50': result.box.ap50[idx],
            'map75': map75,
            'map50_95': result.box.ap[idx],
        }
        rows.append(row)
        model_metrics_table.add_row([
            row['class_name'],
            f"{row['precision']:.4f}",
            f"{row['recall']:.4f}",
            f"{row['f1_score']:.4f}",
            f"{row['map50']:.4f}",
            f"{row['map75']:.4f}",
            f"{row['map50_95']:.4f}",
        ])

    all_map75 = np.mean(result.box.all_ap[:length, 5]) if len(result.box.all_ap) else 0.0
    all_row = {
        'scope': 'all',
        'class_name': 'all',
        'precision': result.results_dict['metrics/precision(B)'],
        'recall': result.results_dict['metrics/recall(B)'],
        'f1_score': np.mean(result.box.f1[:length]) if length else 0.0,
        'map50': result.results_dict['metrics/mAP50(B)'],
        'map75': all_map75,
        'map50_95': result.results_dict['metrics/mAP50-95(B)'],
        'gflops': flops,
        'parameters': n_p,
        'preprocess_s': preprocess_time_per_image / 1000,
        'inference_s': inference_time_per_image / 1000,
        'postprocess_s': postprocess_time_per_image / 1000,
        'fps_total': 1000 / all_time_per_image,
        'fps_inference': 1000 / inference_time_per_image,
        'model_file_size_mb': float(get_weight_size(model_path)),
    }
    rows.append(all_row)
    model_metrics_table.add_row([
        'all',
        f"{all_row['precision']:.4f}",
        f"{all_row['recall']:.4f}",
        f"{all_row['f1_score']:.4f}",
        f"{all_row['map50']:.4f}",
        f"{all_row['map75']:.4f}",
        f"{all_row['map50_95']:.4f}",
    ])

    return model_info_table, model_metrics_table, rows


def save_detection_summary(model, result, model_path, save_dir=None):
    save_dir = Path(save_dir or result.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    model_path = Path(model_path)

    if model.task != 'detect':
        print(f'Skip metrics summary because task is {model.task}, not detect.')
        return

    model_info_table, model_metrics_table, rows = build_detection_tables(model, result, model_path)
    print('-' * 20 + ' Paper comparison metrics ' + '-' * 20)
    print(model_info_table)
    print(model_metrics_table)

    paper_data_path = save_dir / 'paper_data.txt'
    with open(paper_data_path, 'w+', errors='ignore', encoding='utf-8') as f:
        f.write(str(model_info_table))
        f.write('\n')
        f.write(str(model_metrics_table))

    csv_path = save_dir / 'metrics_summary.csv'
    fieldnames = [
        'scope',
        'class_name',
        'precision',
        'recall',
        'f1_score',
        'map50',
        'map75',
        'map50_95',
        'gflops',
        'parameters',
        'preprocess_s',
        'inference_s',
        'postprocess_s',
        'fps_total',
        'fps_inference',
        'model_file_size_mb',
    ]
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, '') for key in fieldnames})

    print(f'Metrics summary saved to {paper_data_path}')
    print(f'CSV summary saved to {csv_path}')
