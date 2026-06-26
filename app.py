import json
import os
import urllib.request
from collections import Counter

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def load_env_file():
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    if not os.path.exists(env_path):
        return

    with open(env_path, encoding="utf-8") as env_file:
        for raw_line in env_file:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue

            if line.startswith("export "):
                line = line[len("export "):]

            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            os.environ.setdefault(key, value)


load_env_file()

# Page config
st.set_page_config(page_title="HYDRA: Automatically Analyze User Reviews for Smarter Product Management", layout="wide")

# Load data
@st.cache_data
def load_data():
    supabase_url = os.getenv("SUPABASE_URL")
    supabase_key = os.getenv("SUPABASE_KEY") or os.getenv("SUPABASE_ANON_KEY")
    table_name = os.getenv("SUPABASE_TABLE", "mvp_reviews")

    if supabase_url and supabase_key:
        try:
            url = f"{supabase_url.rstrip('/')}/rest/v1/{table_name}?select=*"
            request = urllib.request.Request(
                url,
                headers={
                    "apikey": supabase_key,
                    "Authorization": f"Bearer {supabase_key}",
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(request, timeout=20) as response:
                data = json.load(response)
            if data:
                return pd.DataFrame(data)
        except Exception as exc:
            st.warning(f"Unable to load data from Supabase table '{table_name}': {exc}")

    return pd.DataFrame()

df_text = load_data()

Anthropic = None

try:
    from anthropic import Anthropic  # type: ignore
except Exception:
    pass


def get_anthropic_client():
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key or Anthropic is None:
        return None
    return Anthropic(api_key=api_key)


client = get_anthropic_client()


def generate_ai_response(prompt, model=None):
    if client is None:
        return "Anthropic client is not configured. Set ANTHROPIC_API_KEY to enable AI-generated summaries."

    try:
        response = client.messages.create(
            model=model or os.getenv("ANTHROPIC_MODEL", "claude-opus-4-7"),
            max_tokens=700,
            messages=[{"role": "user", "content": prompt}],
        )
        if getattr(response, "content", None):
            return "".join(
                block.text for block in response.content if getattr(block, "type", None) == "text"
            )
        return str(response)
    except Exception as exc:
        return f"Anthropic request failed: {exc}"


def build_ai_data_context(df_source):
    if df_source is None or df_source.empty:
        return "Tidak ada data yang tersedia."

    columns_to_keep = [
        col for col in ["app_name", "app_type", "category", "sentiment", "normalized", "content", "reviewCreatedVersion", "reviewId", "at"]
        if col in df_source.columns
    ]
    if not columns_to_keep:
        columns_to_keep = list(df_source.columns[:8])

    preview_df = df_source[columns_to_keep].head(80).copy()
    preview_df = preview_df.fillna("")
    return preview_df.to_json(orient="records", force_ascii=False)


def answer_question_with_ai(question, df_source):
    if not question or not str(question).strip():
        return "Silakan ketik pertanyaan terlebih dahulu."

    data_context = build_ai_data_context(df_source)
    prompt = (
        "Kamu adalah asisten analitik digital service. Jawab pertanyaan pengguna berdasarkan data berikut. "
        "Gunakan bahasa Indonesia profesional, singkat, jelas, dan berikan insight yang relevan. "
        f"Pertanyaan: {question}\n\nData:\n{data_context}"
    )
    return generate_ai_response(prompt)


# Sidebar
st.sidebar.header("Filters")

# Extract year and quarter for filtering (adjust column name if needed)
if 'date' in df_text.columns:
    df_text['year'] = pd.to_datetime(df_text['date']).dt.year
    df_text['quarter'] = pd.to_datetime(df_text['date']).dt.quarter

# Combo box untuk Type
selected_types = st.sidebar.multiselect(
    "Select Type",
    options=df_text['app_type'].unique(),
    default=[]
)

# Only show other combo boxes if type is selected
if len(selected_types) > 0:
    # Filter data based on selected type for dependent combo boxes
    filtered_by_type = df_text[df_text['app_type'].isin(selected_types)]

    # Combo box untuk Product/App Name
    available_app_names = filtered_by_type['app_name'].dropna().unique()
    selected_product = st.sidebar.selectbox(
        "Select App Name",
        options=[None] + list(available_app_names),
        format_func=lambda x: "Select one" if x is None else str(x),
        index=0,
    )

    # Filter further by selected app name
    filtered_by_type_and_product = filtered_by_type[filtered_by_type['app_name'] == selected_product] if selected_product is not None else filtered_by_type

    # Combo box untuk Review Version
    if 'review_version' in filtered_by_type_and_product.columns:
        available_review_versions = sorted(filtered_by_type_and_product['review_version'].dropna().unique().astype(str))
        if len(available_review_versions) > 0:
            selected_review_versions = st.sidebar.multiselect(
                "Select Review Version",
                options=available_review_versions,
                default=list(available_review_versions)
            )
            filtered_by_type_and_product = filtered_by_type_and_product[filtered_by_type_and_product['review_version'].astype(str).isin(selected_review_versions)]
        else:
            selected_review_versions = []
    else:
        selected_review_versions = []

    # Combo box untuk Sentiment
    available_sentiments = filtered_by_type_and_product['sentiment'].unique()
    selected_sentiments = st.sidebar.multiselect(
        "Select Sentiment",
        options=available_sentiments,
        default=list(available_sentiments)
    )

    # Combo box untuk Category
    available_categories = filtered_by_type_and_product['category'].unique()
    selected_categories = st.sidebar.multiselect(
        "Select Category",
        options=available_categories,
        default=list(available_categories)
    )

    # Combo box untuk Year
    available_years = sorted(filtered_by_type_and_product['year'].unique())
    selected_years = st.sidebar.multiselect(
        "Select Year",
        options=available_years,
        default=available_years
    )

    # Combo box untuk Quarter
    available_quarters = sorted(filtered_by_type_and_product['quarter'].unique())
    selected_quarters = st.sidebar.multiselect(
        "Select Quarter",
        options=available_quarters,
        default=available_quarters
    )
else:
    # If no type selected, set empty values for dependent filters
    selected_product = None
    selected_review_versions = []
    selected_sentiments = []
    selected_categories = []
    selected_years = []
    selected_quarters = []

# Button Analyze
analyze_button = st.sidebar.button("Analyze", key="analyze_btn")

# Initialize session state
if 'filtered_data' not in st.session_state:
    st.session_state.filtered_data = None

# Filter data when button is clicked
if analyze_button:
    filtered_df = df_text[
        (df_text['app_type'].isin(selected_types)) &
        (df_text['app_name'].eq(selected_product) if selected_product is not None else True) &
        (df_text['sentiment'].isin(selected_sentiments)) &
        (df_text['category'].isin(selected_categories)) &
        (df_text['year'].isin(selected_years)) &
        (df_text['quarter'].isin(selected_quarters))
    ]
    
    # Filter by review_version if it exists and was selected
    if 'review_version' in df_text.columns and len(selected_review_versions) > 0:
        filtered_df = filtered_df[filtered_df['review_version'].isin(selected_review_versions)]
    
    st.session_state.filtered_data = filtered_df

# Main content
st.title("HYDRA: Automatically Analyze User Reviews for Smarter Product Management")

# Create tabs
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["Summary", "Usability Report", "Credibility Report", "Appearance Report", "Loyalty Report", "Ask HYDRA"])

# Tab 1: Data Table
with tab1:
    st.header("Summary")
    
    if st.session_state.filtered_data is not None:
        df_display = st.session_state.filtered_data

        #st.write(f"**Total records: {len(df_display)}**")
        #st.dataframe(df_display)
        
        #st.subheader("Records by Category and Sentiment")
        
        categories = ['usability', 'credibility', 'appearance', 'loyalty']
        sentiments = ['positive', 'negative', 'neutral']
        
        breakdown_data = []
        
        for category in categories:
            category_dict = {'Category': category.capitalize()}
            row_total = 0
            for sentiment in sentiments:
                count = len(df_display[(df_display['category'] == category) & (df_display['sentiment'] == sentiment)])
                category_dict[sentiment.capitalize()] = count
                row_total += count
            category_dict['Total'] = row_total
            breakdown_data.append(category_dict)
        
        # Add total row
        total_row = {'Category': 'Total'}
        grand_total = 0
        for sentiment in sentiments:
            col_total = sum(len(df_display[(df_display['category'] == cat) & (df_display['sentiment'] == sentiment)]) for cat in categories)
            total_row[sentiment.capitalize()] = col_total
            grand_total += col_total
        total_row['Total'] = grand_total
        breakdown_data.append(total_row)
        
        #breakdown_df = pd.DataFrame(breakdown_data)
        #st.dataframe(breakdown_df, use_container_width=True)
        
        # Create summary data
        categories = ['usability', 'credibility', 'appearance', 'loyalty']
        sentiments = ['positive', 'negative', 'neutral']
        
        summary_data = {
            'App Type': [],
            'App Name': [],
            'Category': [],
            'Positive': [],
            'Negative': [],
            'Neutral': []
        }
        
        for category in categories:
            df_cat = df_display[df_display['category'] == category]
            summary_data['App Type'].append(', '.join(df_cat['app_type'].unique().astype(str)))
            summary_data['App Name'].append(', '.join(df_cat['app_name'].unique().astype(str)))
            summary_data['Category'].append(category.capitalize())
            summary_data['Positive'].append(len(df_cat[df_cat['sentiment'] == 'positive']))
            summary_data['Negative'].append(len(df_cat[df_cat['sentiment'] == 'negative']))
            summary_data['Neutral'].append(len(df_cat[df_cat['sentiment'] == 'neutral']))
        
        # Create grouped bar chart
        fig = go.Figure(data=[
            go.Bar(name='Positive', x=summary_data['Category'], y=summary_data['Positive'], marker_color='#2ca02c', text=summary_data['Positive'], textposition='auto'),
            go.Bar(name='Negative', x=summary_data['Category'], y=summary_data['Negative'], marker_color='#d62728', text=summary_data['Negative'], textposition='auto'),
            go.Bar(name='Neutral', x=summary_data['Category'], y=summary_data['Neutral'], marker_color='#1f77b4', text=summary_data['Neutral'], textposition='auto')
        ])
        
        fig.update_layout(
            barmode='group',
            title='Review Distribution by Category and Sentiment',
            xaxis_title='Category',
            yaxis_title='Count',
            height=500,
            hovermode='x unified',
            legend=dict(
                orientation='h',
                yanchor='bottom',
                y=1.02,
                xanchor='right',
                x=1
            )
        )
        
        st.plotly_chart(fig, use_container_width=True)
        #st.write(f"Total records: {len(df_display)}")

        st.write(
            generate_ai_response(
                "Kamu adalah pakar manajemen digital service, tugasmu adalah Baca data berikut tuliskan paragraf sepanjang 120 kata berbahasa Indonesia professional yang diawali dengan mengenalkan nama app, menyebutkan informasi garis besar seperti total respon, komposisi sentiment (jumlah dan persentase), tren umum menunjukkan apa, dampaknya untuk perusahaan, beberapa rencana tindak lanjut yang harus dilakukan perusahaan secara garis besar."
                f"{summary_data}"
            )
        )

    else:
        st.info("Click 'Analyze' button to display data")
        
dfx_usability = df_text.loc[df_text['category'] == 'usability']
dfx_credibility = df_text.loc[df_text['category'] == 'credibility']
dfx_appearance = df_text.loc[df_text['category'] == 'appearance']
dfx_loyalty = df_text.loc[df_text['category'] == 'loyalty']

@st.dialog("Positive Reviews")
def show_positive_modal(df_pos):
    if len(df_pos) > 0:
        st.dataframe(df_pos, use_container_width=True, height=500)
        st.write(f"Total: {len(df_pos)} positive reviews")
    else:
        st.info("No positive reviews")

@st.dialog("Negative Reviews")
def show_negative_modal(df_neg):
    if len(df_neg) > 0:
        st.dataframe(df_neg, use_container_width=True, height=500)
        st.write(f"Total: {len(df_neg)} negative reviews")
    else:
        st.info("No negative reviews")

@st.dialog("Neutral Reviews")
def show_neutral_modal(df_neu):
    if len(df_neu) > 0:
        st.dataframe(df_neu, use_container_width=True, height=500)
        st.write(f"Total: {len(df_neu)} neutral reviews")
    else:
        st.info("No neutral reviews")

@st.dialog("Detailed Data")
def show_detailed_data_modal(df_provided):
    if len(df_provided) > 0:
        st.dataframe(df_provided, use_container_width=True, height=500)
        st.write(f"Total: {len(df_provided)} records")
    else:
        st.info("No data available")

def analyze_with_ai(dfs_to_analyze):
    st.write(
        generate_ai_response(
            "Kamu adalah pakar manajemen digital service, tugasmu adalah ringkas dalam maksimal 5 tema review yang dominan diutarakan dengan bahasa Indonesia professional. tuliskan tanpa pembukaan dan penutup."
            f"{dfs_to_analyze}"
        )
    )


def summarize_with_ai(dfs_to_summarize):
    st.write(
        generate_ai_response(
            "Kamu adalah pakar manajemen digital service, tugasmu adalah menulis laporan dalam 1 paragraf naratif dengan gaya bahasa Indonesia professional yang mengenai informasi garis besar yang terkandung dalam data berikut"
            f"{dfs_to_summarize}"
        )
    )

def summarize(df_to_sum,category_to_sum):
    df_to_sum = df_to_sum[(df_to_sum['category'] == category_to_sum)]
    dfx = df_to_sum[['app_name','normalized','category','sentiment']]
    
    if len(df_to_sum) > 0:
        summarize_with_ai(dfx)
    else:
        st.info("No data available for analysis")

def strategize(df1,category,sentiment):
    df1 = df1[(df1['category'] == category) & (df1['sentiment'] == sentiment)]
    df1 = df1[['app_name','normalized','category','sentiment']]
    
    if len(df1) > 0:
        analyze_with_ai(df1)
    else:
        st.info("No data available for analysis")

def provide_data(df_to_select,category_to_select):
    df_to_select = df_to_select[(df_to_select['category'] == category_to_select)]
    df_provided = df_to_select[['reviewId','at','app_name','reviewCreatedVersion','content','normalized','category','sentiment']]
    
    if len(df_provided) > 0:
        if st.button("📊 Show Data", key=f"show_data_{category_to_select}"):
            show_detailed_data_modal(df_provided)
    else:
        st.info("No data available")


with tab2:
    st.header("Usability Report")
    if st.session_state.filtered_data is not None:
        summarize(st.session_state.filtered_data, "usability")
        st.subheader("Positive Reviews", divider="green")
        strategize(st.session_state.filtered_data, "usability", "positive")
        st.subheader("Negative Reviews", divider="red")
        strategize(st.session_state.filtered_data, "usability", "negative")
        st.subheader("Neutral Reviews", divider="blue")
        strategize(st.session_state.filtered_data, "usability", "neutral")
        st.subheader("Dataset", divider="violet")
        provide_data(st.session_state.filtered_data, "usability")
    else:
        st.info("Click 'Analyze' button to display analysis")

with tab3:
    st.header("Credibility Report")
    if st.session_state.filtered_data is not None:
        summarize(st.session_state.filtered_data, "credibility")
        st.subheader("Positive Reviews", divider="green")
        strategize(st.session_state.filtered_data, "credibility", "positive")
        st.subheader("Negative Reviews", divider="red")
        strategize(st.session_state.filtered_data, "credibility", "negative")
        st.subheader("Neutral Reviews", divider="blue")
        strategize(st.session_state.filtered_data, "credibility", "neutral")
        st.subheader("Dataset", divider="violet")
        provide_data(st.session_state.filtered_data, "credibility")
    else:
        st.info("Click 'Analyze' button to display analysis")

with tab4:
    st.header("Appearance Report")
    if st.session_state.filtered_data is not None:
        summarize(st.session_state.filtered_data, "appearance")
        st.subheader("Positive Reviews", divider="green")
        strategize(st.session_state.filtered_data, "appearance", "positive")
        st.subheader("Negative Reviews", divider="red")
        strategize(st.session_state.filtered_data, "appearance", "negative")
        st.subheader("Neutral Reviews", divider="blue")
        strategize(st.session_state.filtered_data, "appearance", "neutral")
        st.subheader("Dataset", divider="violet")
        provide_data(st.session_state.filtered_data, "appearance")
    else:
        st.info("Click 'Analyze' button to display analysis")

with tab5:
    st.header("Loyalty Report")
    if st.session_state.filtered_data is not None:
        summarize(st.session_state.filtered_data, "loyalty")
        st.subheader("Positive Reviews", divider="green")
        strategize(st.session_state.filtered_data, "loyalty", "positive")
        st.subheader("Negative Reviews", divider="red")
        strategize(st.session_state.filtered_data, "loyalty", "negative")
        st.subheader("Neutral Reviews", divider="blue")
        strategize(st.session_state.filtered_data, "loyalty", "neutral")
        st.subheader("Dataset", divider="violet")
        provide_data(st.session_state.filtered_data, "loyalty")
    else:
        st.info("Click 'Analyze' button to display analysis")

with tab6:
    st.header("Ask HYDRA")
    st.write("Ajukan pertanyaan apa saja tentang ulasan dan performa produk berdasarkan data yang sedang dipilih.")

    source_df = st.session_state.filtered_data if st.session_state.filtered_data is not None and not st.session_state.filtered_data.empty else df_text
    question = st.text_area(
        "Pertanyaan",
        placeholder="Contoh: Apa masalah utama yang paling sering muncul di kategori usability?",
        key="ask_hydra_question",
    )

    if st.button("Jawab", key="ask_hydra_button"):
        if source_df is not None and not source_df.empty:
            answer = answer_question_with_ai(question, source_df)
            st.subheader("Jawaban HYDRA")
            st.write(answer)
        else:
            st.info("Belum ada data yang tersedia untuk dianalisis.")