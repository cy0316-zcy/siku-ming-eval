import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TAB = ROOT / "outputs" / "tables"
FIG = ROOT / "outputs" / "figures"

st.set_page_config(
    page_title="四库总目明代提要研究",
    page_icon="📚",
    layout="wide",
)

st.title("《四库全书总目》明代著述提要的评价话语研究")
st.caption("数据来源：殆知阁《四库全书总目提要》EPUB；明代提要 4,004 篇")

page = st.sidebar.radio(
    "页面导航",
    [
        "数据概览",
        "关键词",
        "共词网络",
        "主题模型",
        "降维可视化",
        "分类与聚类",
        "知识图谱",
        "智能问答",
    ],
)


def show_image(filename, caption=""):
    path = FIG / filename
    if path.exists():
        st.image(str(path), caption=caption, use_column_width=True)
    else:
        st.info(f"未找到图片：{filename}")


def read_json(filename):
    path = TAB / filename
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


if page == "数据概览":
    st.header("数据概览")
    stats = read_json("step2_eda_stats.json")
    if stats:
        st.json(stats)
    cols = st.columns(2)
    for i, name in enumerate([
        "step2_parts.png", "step2_record_type.png",
        "step2_length.png", "step2_categories.png",
        "step2_part_record.png", "step2_topwords.png",
    ]):
        with cols[i % 2]:
            show_image(name, name)

elif page == "关键词":
    st.header("关键词提取")
    for filename in ["step3_tfidf.csv", "step3_textrank.csv", "step3_keybert.csv"]:
        path = TAB / filename
        if path.exists():
            st.subheader(filename)
            st.dataframe(pd.read_csv(path).head(50), use_container_width=True)
    for name in ["step3_tfidf.png", "step3_textrank.png"]:
        show_image(name, name)

elif page == "共词网络":
    st.header("关键词共词网络")
    metrics = read_json("step4_metrics.json")
    if metrics:
        st.json(metrics)
    for filename in ["step4_eval_by_part.csv", "step4_eval_by_record.csv"]:
        path = TAB / filename
        if path.exists():
            st.subheader(filename)
            st.dataframe(pd.read_csv(path), use_container_width=True)
    show_image("step4_network.png", "关键词共词网络")

elif page == "主题模型":
    st.header("主题模型")
    for filename in ["step7_lda.html", "step7_bertopic.html", "step7_bertopic_bar.html"]:
        path = FIG / filename
        if path.exists():
            st.subheader(filename)
            components.html(
                path.read_text(encoding="utf-8"),
                height=700,
                scrolling=True,
            )
    show_image("step7_lda_topics.png", "LDA 主题词矩阵")
    for filename in ["step7_lda_terms.csv", "step7_bertopic_info.csv"]:
        path = TAB / filename
        if path.exists():
            st.subheader(filename)
            st.dataframe(pd.read_csv(path).head(100), use_container_width=True)

elif page == "降维可视化":
    st.header("t-SNE / UMAP 降维")
    for name in ["step8_tsne.png", "step8_tsne_record.png",
                 "step8_umap.png", "step8_umap_record.png"]:
        show_image(name, name)

elif page == "分类与聚类":
    st.header("文本分类与聚类")
    for filename in ["step9_part_metrics.csv", "step9_record_type_metrics.csv",
                     "step9_cluster_metrics.csv"]:
        path = TAB / filename
        if path.exists():
            st.subheader(filename)
            st.dataframe(pd.read_csv(path), use_container_width=True)
    for name in ["step9_part_confusion.png", "step9_record_type_confusion.png"]:
        show_image(name, name)

elif page == "知识图谱":
    st.header("知识图谱")
    for filename in ["step6_metrics.json", "step6_llm_summary.json"]:
        data = read_json(filename)
        if data:
            st.subheader(filename)
            st.json(data)
    show_image("step6_kg.png", "规则抽取全量知识图谱")
    show_image("step6_llm_kg.png", "DeepSeek 提示词抽取小样本图谱")
    for filename in ["step6_entities.csv", "step6_llm_entities.csv",
                     "step6_llm_triples.csv"]:
        path = TAB / filename
        if path.exists():
            st.subheader(filename)
            st.dataframe(pd.read_csv(path).head(100), use_container_width=True)

elif page == "智能问答":
    st.header("智能问答")
    try:
        from rag_engine import RagEngine

        @st.cache_resource
        def get_engine():
            return RagEngine()

        engine = get_engine()
        question = st.text_input(
            "输入问题：",
            placeholder="例如：四库如何评价杨慎的著作？"
        )
        if st.button("提问") and question.strip():
            result = engine.answer(question.strip())
            st.subheader("回答")
            st.write(result["answer"])
            st.subheader("来源")
            st.dataframe(pd.DataFrame(result["sources"]))
    except Exception as e:
        st.info(
            "智能问答页面需要第 11 步的 `src/rag_engine.py`；"
            "完成第 11 步后会自动启用。"
        )
        st.code(repr(e))