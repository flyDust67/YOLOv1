import os
import csv


def generate_csv(txt_file, csv_name):
    if not os.path.exists(txt_file):
        print(f"找不到 {txt_file}，请确认已经运行了 voc_label.py 并生成了合并后的 txt。")
        return

    with open(txt_file, "r") as f:
        lines = f.readlines()

    with open(csv_name, mode="w", newline="") as f:
        writer = csv.writer(f)
        for line in lines:
            line = line.strip()  # 去掉换行符
            if not line: continue

            # 使用 os.path.basename 自动处理 Windows/Linux 的斜杠
            image_name = os.path.basename(line)
            # 确保后缀匹配，有时 VOC 会有 .jpeg 或 .png（虽然 VOC 主体是 .jpg）
            label_name = image_name.replace(".jpg", ".txt")

            writer.writerow([image_name, label_name])

    print(f"成功生成 {csv_name}，共 {len(lines)} 条数据。")


# 执行生成
generate_csv("train.txt", "train.csv")
generate_csv("test.txt", "test.csv")