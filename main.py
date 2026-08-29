import os
import glob
import re
from collections import Counter
from itertools import combinations

import pandas as pd
import numpy as np

# สำหรับ Visualization Graph
import networkx as nx
from pyvis.network import Network

# สำหรับ SPECTER2 Model
import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer
from adapters import AutoAdapterModel
from sklearn.preprocessing import normalize


def read_csv_safe(file_path):
    """ฟังก์ชันช่วยอ่านไฟล์ CSV ป้องกันปัญหา UnicodeDecodeError"""
    encodings = ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252']
    for enc in encodings:
        try:
            return pd.read_csv(file_path, encoding=enc)
        except (UnicodeDecodeError, Exception):
            continue
    raise ValueError(f"ไม่สามารถอ่านไฟล์ {file_path} ด้วย encoding ใดๆ ได้")


def main():
    print("=========================================")
    print(" 1. DATA COLLECTION & MERGING")
    print("=========================================")
    # ค้นหาไฟล์ CSV ทั้งในโฟลเดอร์ data และ Data
    csv_files = glob.glob("data/*.csv") + glob.glob("Data/*.csv")
    if not csv_files:
        print("❌ ไม่พบไฟล์ CSV ในโฟลเดอร์ data/ หรือ Data/ กรุณาตรวจสอบอีกครั้ง")
        return

    df_list = []
    for file in csv_files:
        subject_name = os.path.basename(file).replace('.csv', '')
        try:
            temp_df = read_csv_safe(file)
            temp_df['subject_category'] = subject_name
            df_list.append(temp_df)
            print(f"  - โหลดไฟล์สำเร็จ: {os.path.basename(file)} ({len(temp_df)} รายการ)")
        except Exception as e:
            print(f"  ❌ ไม่สามารถอ่านไฟล์ {file} ได้: {e}")

    if not df_list:
        print("❌ ไม่สามารถโหลดไฟล์ CSV ได้เลย")
        return

    df_all = pd.concat(df_list, ignore_index=True)
    print(f"\nจำนวนข้อมูลทั้งหมดก่อน Clean: {len(df_all)} รายการ")

    # เลือกเฉพาะคอลัมน์ที่โจทย์กำหนด
    selected_cols = {
        "Title": "title",
        "Abstract": "abstract",
        "Author Keywords": "author_keywords",
        "Index Keywords": "index_keywords",
        "subject_category": "subject"
    }
    
    # ตรวจสอบว่าคอลัมน์ใน CSV ตรงกับที่กำหนดหรือไม่
    missing_cols = [col for col in selected_cols.keys() if col not in df_all.columns]
    if missing_cols:
        print(f"❌ ไม่พบคอลัมน์ต่อไปนี้ในไฟล์ CSV: {missing_cols}")
        print(f"คอลัมน์ที่มีอยู่ได้แก่: {list(df_all.columns)}")
        return

    df = df_all[list(selected_cols.keys())].rename(columns=selected_cols)

    print("\n=========================================")
    print(" 2. DATA CLEANING & DEDUPLICATION")
    print("=========================================")
    # 2.1 ลบข้อมูลซ้ำข้าม Subject (ถ้าปรากฏ > 1 Subject ให้ตัดออกทั้งหมดตามโจทย์)
    subject_counts = df.groupby('title')['subject'].nunique()
    valid_titles = subject_counts[subject_counts == 1].index
    df_cleaned = df[df['title'].isin(valid_titles)].copy()
    print(f"จำนวนบทความหลังลบตัวซ้ำข้าม Subject: {len(df_cleaned)} รายการ")

    # 2.2 ฟังก์ชัน Clean ข้อความขยะ (Copyright, URL)
    def clean_text(text):
        if not isinstance(text, str):
            return ""
        text = re.sub(r'Copyright\s*\(c\).*?License\.?', '', text, flags=re.IGNORECASE)
        text = re.sub(r'©.*All rights reserved\.?', '', text, flags=re.IGNORECASE)
        text = re.sub(r'https?://\S+', '', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    for col in ['title', 'abstract', 'author_keywords', 'index_keywords']:
        df_cleaned[col] = df_cleaned[col].fillna("").apply(clean_text)

    # ลบบทความที่ไม่มี Abstract ออก
    df_cleaned = df_cleaned[df_cleaned['abstract'] != ""].reset_index(drop=True)
    print(f"จำนวนข้อมูลสุทธิหลังทำความสะอาด: {len(df_cleaned)} รายการ")

    print("\n=========================================")
    print(" 3. KEYWORD NETWORK VISUALIZATION (.HTML)")
    print("=========================================")
    pair_counts = Counter()
    node_counts = Counter()

    for keywords_str in df_cleaned['author_keywords']:
        if not keywords_str:
            continue
        kw_list = [k.strip().lower() for k in keywords_str.split(';') if k.strip()]
        for kw in kw_list:
            node_counts[kw] += 1
        for pair in combinations(set(kw_list), 2):
            pair_counts[tuple(sorted(pair))] += 1

    # ดึง Top 50 Keywords มาสร้าง Graph
    top_keywords = set([kw for kw, _ in node_counts.most_common(50)])
    G = nx.Graph()

    for (k1, k2), weight in pair_counts.items():
        if k1 in top_keywords and k2 in top_keywords and weight > 2:
            G.add_edge(k1, k2, weight=weight)

    net = Network(height="750px", width="100%", bgcolor="#222222", font_color="white")
    net.from_nx(G)

    for node in net.nodes:
        node['size'] = node_counts[node['id']] * 1.5

    # บันทึกเป็นไฟล์ HTML สำหรับเปิดบนเบราว์เซอร์
    html_output = "keyword_cooccurrence_network.html"
    net.save_graph(html_output)
    print(f"✅ บันทึกไฟล์ HTML สำเร็จ: {html_output}")

    print("\n=========================================")
    print(" 4. FEATURE VECTOR & SPECTER2 EMBEDDING")
    print("=========================================")
    # รวม Text ทุกส่วนตามแพตเทิร์นโจทย์
    def combine_text(row):
        text_parts = []
        if row["title"]:
            text_parts.append(f"Title: {row['title']}")
        if row["abstract"]:
            text_parts.append(f"Abstract: {row['abstract']}")
        if row["author_keywords"]:
            text_parts.append(f"Author keywords: {row['author_keywords']}")
        if row["index_keywords"]:
            text_parts.append(f"Index keywords: {row['index_keywords']}")
        return "\n".join(text_parts)

    df_cleaned["embedding_text"] = df_cleaned.apply(combine_text, axis=1)

    # โหลด SPECTER2 Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"ใช้ประมวลผลบน Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained("allenai/specter2_base")
    model = AutoAdapterModel.from_pretrained("allenai/specter2_base")
    model.load_adapter("allenai/specter2", source="hf", load_as="proximity", set_active=True)
    model = model.to(device)
    model.eval()

    # สร้าง Embeddings
    texts = df_cleaned["embedding_text"].tolist()
    batch_size = 16
    all_embeddings = []

    for i in tqdm(range(0, len(texts), batch_size), desc="Generating Embeddings"):
        batch_texts = texts[i:i + batch_size]
        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(device)

        with torch.inference_mode():
            outputs = model(**inputs)
            embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            all_embeddings.append(embeddings)

    raw_embeddings = np.vstack(all_embeddings)
    normalized_embeddings = normalize(raw_embeddings, norm='l2')

    print(f"\n✅ สร้าง Feature Vector สำเร็จ! Shape: {normalized_embeddings.shape}")
    
    # บันทึกข้อมูลที่ Clean แล้วเป็น CSV
    df_cleaned.to_csv("scopus_cleaned.csv", index=False)
    print("✅ บันทึกไฟล์ scopus_cleaned.csv เรียบร้อยแล้ว")


if __name__ == "__main__":
    main()