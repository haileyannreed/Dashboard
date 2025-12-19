import dash
from dash import dcc, html, Input, Output, State
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from scipy import stats
import os
from scipy.cluster.hierarchy import linkage, leaves_list

# ============================================
# TEXT CONTENT
# ============================================

OVERVIEW_TEXT = """
## Overview

#### **Dashboard Objective:**

This dashboard visualizes the methodology and findings from my research in **Quantitative Macroeconomic Forecasting**, where Artificial Neural Networks (ANNs) are trained to nowcast U.S. GDP using monthly economic indicators.

#### **Research Goal:**

GDP is released with a 1–3 month delay, meaning policymakers, firms, and financial markets often act without knowing the true state of the economy.
Accurate nowcasts are essential for:
Federal Reserve policy decisions (interest rates, recession monitoring)
Portfolio allocation and risk modeling on Wall Street
Early warning systems for economic downturns
Government budgeting and fiscal planning
Nowcasting uses higher-frequency data (monthly) to estimate the current quarter's GDP before the official release.

### The Dataset
#### **Predictor Panel, X**

I train my ANNs models using the FRED-MD dataset, a panel of 126 monthly U.S. macroeconomic indicators, curated by McCracken & Ng, Federal Reserve Bank of St. Louis.

**Coverage**: 1960–2024 (774 monthly observations)

**Categories**:
  1. Output & Income (17 indicators)
  2. Labor Market (32 indicators)
  3. Housing (10 indicators)
  4. Consumption & Orders (14 indicators)
  5. Money & Credit (14 indicators)
  6. Interest Rates & Exchange Rates (22 indicators)
  7. Prices (21 indicators)
  8. Stock Market (6 indicators)

**Transforms**
Each variable includes a TCODE transformation ensuring statistical stationarity.

#### **Target Variable, y**

- *Source*: *GDPC1*, Federal Reserve Economic Data (FRED), quarterly GDP reports
- *Transformation*: Quarter-over-quarter growth (QoQ%)
- *Alignment*: Resampled to monthly frequency for comparison

"""

Models1_TEXT = """
## Traditional Statistical Methods

### Limitations

Traditional macroeconomic nowcasting models, such as the Dynamic Factor Model (DFM), use **correlation** and **PCA** to identify relevant features. These approaches capture co-movement in the data but struggle to identify predictive relationships.
"""

Models2_TEXT = """

## Correlation captures co-movement, not predictive features
Correlation tells us how strongly two variables move together, but it does not capture timing.
 A variable can have a strong correlation with GDP even if it:
moves after GDP changes (lagging → not predictive)
moves simultaneously with GDP (coincident → not helpful for forecasting)

However, for nowcasting, we need leading indicators, variables that move before GDP shifts.

**Correlation Cannot Distinguish:**
Leading Indicators → predictive
Coincident Indicators → not helpful
Lagging Indicators → useless, potentially misleading

This is why a variable may look promising in a scatterplot but still be useless for prediction.
"""

Models3_TEXT = """


## PCA selects features without ever looking at GDP
PCA, the core of many statistical nowcasting methods, operates only on the predictor matrix (X). It finds directions of maximum shared variance, never seeing GDP.

This means PCA may emphasize lagging or coincident economic series in creating the input panel.

## Statistical Methods cannot learn nonlinear or complex relationships

Correlation and PCA assume linear relationships, but the reality is that macroeconomic data often contains nonlinear relationships
"""

TRAINING_TEXT = """
### Training

Training sequential deep-learning models requires feeding the network **ordered sequences** of past data.
Because the goal is to predict GDP for a given quarter, each model is trained on sliding windows of
historical FRED-MD indicators, where the model learns patterns over time rather than from single
observations.

#### **Sequence Lengths**
In this project, we evaluate four different sequence lengths:

- **8 months**
- **16 months**
- **36 months**
- **48 months**

Shorter sequences capture more **recent, fast-changing** economic conditions, while longer sequences
allow the model to learn **broader macroeconomic cycles**. Testing multiple sequence lengths helps
identify which temporal horizon provides the most predictive power for GDP nowcasting.

#### **Information Sets (M1, M2, M3)**
Economic data are not fully available on the first day of each month.
To simulate realistic data availability, we train and evaluate models under three "information-set"
scenarios:

- **M1:** 1 month of data available at the time of the nowcast
- **M2:** 2 months of data available
- **M3:** 3 months of data available

These information sets reflect how much real-world data a forecaster would actually have access to
when producing a nowcast for the current quarter.

#### **Combinatorial Training**
Each model type is trained under **all combinations** of:

- 4 sequence lengths ×
- 3 information sets (M1, M2, M3)

This comprehensive approach ensures that we identify the **optimal configuration** for every model,
rather than assuming a single fixed sequence or information availability level. It also provides a
more fair and rigorous comparison across models.

The visuals below show how each of these sequence–info-set combinations is constructed during training.
"""

# ============================================
# LOAD DATA
# ============================================

# Load FRED-MD stationary
FREDMD_STATIONARY = "fredmd_stationary.csv"
df_fred_stat = pd.read_csv(FREDMD_STATIONARY)
df_fred_stat['DATE'] = pd.to_datetime(df_fred_stat['DATE'])
df_fred_stat = df_fred_stat.set_index('DATE').sort_index()

# Load FRED-MD raw
FREDMD_RAW = "fredmd_raw.csv"
df_fred_raw = pd.read_csv(FREDMD_RAW)
df_fred_raw['DATE'] = pd.to_datetime(df_fred_raw['DATE'])
df_fred_raw = df_fred_raw.set_index('DATE').sort_index()

# Load GDP raw & stationary
df_gdp_raw = pd.read_csv('gdp_raw.csv', index_col=0)
df_gdp_stat = pd.read_csv('gdp_stationary.csv', index_col=0)

# Convert index to datetime
df_gdp_raw.index = pd.to_datetime(df_gdp_raw.index)
df_gdp_stat.index = pd.to_datetime(df_gdp_stat.index)

# Resample quarterly GDP to monthly (forward fill)
df_gdp_raw_monthly = df_gdp_raw.resample('ME').interpolate(method='linear')
df_gdp_stat_monthly = df_gdp_stat.resample('ME').interpolate(method='linear')

# Join stationary data
df_all = df_fred_stat.join(df_gdp_stat_monthly, how='inner')
has_gdp = 'GDP_qoq' in df_all.columns

# ============================================
# CREATE BENCHMARK PLOTS
# ============================================

def create_dfm_naive_plot(dfm_csv_path, naive_csv_path, eval_period='PRE'):
    dfm = pd.read_csv(dfm_csv_path)
    dfm['date'] = pd.to_datetime(dfm['date'])
    dfm = dfm.sort_values('date')

    naive = pd.read_csv(naive_csv_path)
    naive.columns = ['date', 'y_pred']
    naive['date'] = pd.to_datetime(naive['date'])
    naive = naive.dropna()
    naive = naive.sort_values('date')

    merged = dfm.merge(naive, on='date', how='inner', suffixes=('_dfm', '_naive'))

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=merged['date'],
        y=merged['y_true'],
        mode='lines',
        name='Actual GDP growth',
        line=dict(color='gray', width=2),
        hovertemplate='<b>Actual</b><br>Date: %{x|%Y-%m}<br>GDP Growth: %{y:.2f}%<extra></extra>'
    ))

    fig.add_trace(go.Scatter(
        x=merged['date'],
        y=merged['y_pred_naive'],
        mode='lines',
        name='Nowcast: Naive',
        line=dict(color='cornflowerblue', width=2),
        hovertemplate='<b>Naive</b><br>Date: %{x|%Y-%m}<br>Prediction: %{y:.2f}%<extra></extra>'
    ))

    fig.add_trace(go.Scatter(
        x=merged['date'],
        y=merged['y_pred_dfm'],
        mode='lines',
        name='Nowcast: DFM',
        line=dict(color='violet', width=2),
        hovertemplate='<b>DFM (M3)</b><br>Date: %{x|%Y-%m}<br>Prediction: %{y:.2f}%<extra></extra>'
    ))

    title = f'GDP Growth Nowcasts: DFM vs Naive Benchmark ({eval_period})'

    fig.update_layout(
        title=title,
        xaxis_title='Date',
        yaxis_title='GDP Growth (%)',
        template='plotly_white',
        hovermode='x unified',
        legend=dict(
            x=0.02,
            y=0.98,
            bgcolor='rgba(255,255,255,0.8)',
            bordercolor='black',
            borderwidth=1
        ),
        height=500,
        font=dict(size=12)
    )

    fig.add_hline(y=0, line_dash="dot", line_color="gray", opacity=0.5)

    return fig

bench_pre = create_dfm_naive_plot(
    dfm_csv_path='DFM_PRE_U=M3.csv',
    naive_csv_path='naive_baseline.csv',
    eval_period='PRE'
)

bench_full = create_dfm_naive_plot(
    dfm_csv_path='DFM_FULL_U=M3.csv',
    naive_csv_path='naive_baseline.csv',
    eval_period='FULL'
)

# ============================================
# CREATE CORRELATION PLOTS
# ============================================

# Compute correlations
corr = df_all.corr()
corr_gdp = corr[['GDP_qoq']].copy()
corr_gdp = corr_gdp.drop(index='GDP_qoq')
corr_gdp = corr_gdp.reindex(corr_gdp['GDP_qoq'].abs().sort_values(ascending=False).index)

# Top 15 features
top_n = 15
top_feats = corr_gdp.head(top_n).index.tolist()

# Scatter plots
rows = 3
cols = 5
scat_fig = make_subplots(
    rows=rows,
    cols=cols,
    subplot_titles=top_feats,
    horizontal_spacing=0.05,
    vertical_spacing=0.12,
)

row = 1
col = 1
for feat in top_feats:
    scat_fig.add_trace(
        go.Scatter(
            x=df_all[feat],
            y=df_all['GDP_qoq'],
            mode='markers',
            marker=dict(size=3, opacity=0.6),
            name=feat,
            showlegend=False,
        ),
        row=row,
        col=col
    )
    col += 1
    if col > cols:
        col = 1
        row += 1

scat_fig.update_layout(
    title="Top 15 Indicators vs GDP (stationary)",
    template="plotly_white",
    height=800,
    width=1100,
    margin=dict(l=40, r=40, t=80, b=40),
)
scat_fig.update_xaxes(tickfont=dict(size=8))
scat_fig.update_yaxes(tickfont=dict(size=8))

# Bar chart
import plotly.express as px

corr_bar_fig = px.bar(
    corr_gdp,
    x='GDP_qoq',
    y=corr_gdp.index,
    orientation='h',
    title='Correlation with GDP (Stationary)',
)
corr_bar_fig.update_layout(
    yaxis={'categoryorder': 'total ascending'},
    template='plotly_white',
    margin=dict(l=40, r=40, t=60, b=40)
)

# Heatmap
df_gdp_top = df_all[top_feats + ['GDP_qoq']]
corr_gdp_small = df_gdp_top.corr()
corr_ind_only = corr_gdp_small.loc[top_feats, top_feats]
Z2 = linkage(corr_ind_only, method='ward')
order2 = leaves_list(Z2)
ordered_feats = corr_ind_only.index[order2].tolist()
final_order = ['GDP_qoq'] + ordered_feats
corr_gdp_reordered = corr_gdp_small.loc[final_order, final_order]

heatmap_gdp_fig = px.imshow(
    corr_gdp_reordered,
    color_continuous_scale='RdBu_r',
    zmin=-1,
    zmax=1,
    title='GDP and Top Indicators (Stationary)',
    aspect='equal'
)
heatmap_gdp_fig.update_layout(
    template='plotly_white',
    width=350,
    height=350,
    margin=dict(l=40, r=40, t=60, b=40),
    coloraxis_colorbar=dict(title='corr')
)
heatmap_gdp_fig.update_xaxes(side='top', tickangle=45)
heatmap_gdp_fig.update_yaxes(autorange='reversed')

# Justification plot
def zscore(s):
    return (s - s.mean()) / s.std()

laggy_var = 'INDPRO'
good_var = 'DMANEMP'
gdp_col = 'GDP_qoq'

gdp_z = zscore(df_all[gdp_col])
unrate_z = zscore(df_all[laggy_var])
indpro_z = zscore(df_all[good_var])

r_unrate = df_all[laggy_var].corr(df_all[gdp_col])
r_indpro = df_all[good_var].corr(df_all[gdp_col])

fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=[
        f"INDPRO vs GDP (r = {r_unrate:.2f})",
        "INDPRO and GDP over time (z-scored)",
        f"DMANEMP vs GDP (r = {r_indpro:.2f})",
        "DMANEMP and GDP over time (z-scored)"
    ],
    vertical_spacing=0.15,
    horizontal_spacing=0.1,
    shared_yaxes=False
)

fig.add_trace(
    go.Scatter(
        x=df_all[laggy_var],
        y=df_all[gdp_col],
        mode='markers',
        marker=dict(size=4, opacity=0.6),
        name='INDPRO vs GDP'
    ),
    row=1, col=1
)

fig.add_trace(
    go.Scatter(
        x=df_all.index,
        y=gdp_z,
        mode='lines',
        name='GDP (z)',
        line=dict(width=2)
    ),
    row=1, col=2
)
fig.add_trace(
    go.Scatter(
        x=df_all.index,
        y=unrate_z,
        mode='lines',
        name='INDPRO (z)',
        line=dict(width=2)
    ),
    row=1, col=2
)

fig.add_trace(
    go.Scatter(
        x=df_all[good_var],
        y=df_all[gdp_col],
        mode='markers',
        marker=dict(size=4, opacity=0.6),
        name='DMANEMP vs GDP'
    ),
    row=2, col=1
)

fig.add_trace(
    go.Scatter(
        x=df_all.index,
        y=gdp_z,
        mode='lines',
        name='GDP (z)',
        line=dict(width=2)
    ),
    row=2, col=2
)
fig.add_trace(
    go.Scatter(
        x=df_all.index,
        y=indpro_z,
        mode='lines',
        name='DMANEMP (z)',
        line=dict(width=2)
    ),
    row=2, col=2
)

fig.update_layout(
    title="Correlation vs Predictiveness: Lagging vs Coincident Indicators",
    template="plotly_white",
    height=900,
    margin=dict(l=40, r=40, t=60, b=40),
    legend=dict(
        x=1.02,
        y=0.5,
        xanchor="left",
        yanchor="middle",
        bgcolor="rgba(0,0,0,0)"
    )
)

fig.update_xaxes(range=["2018-01-01", "2021-12-31"], row=1, col=2)
fig.update_xaxes(range=["2007-01-01", "2010-12-31"], row=2, col=2)
fig.update_xaxes(tickfont=dict(size=9))
fig.update_yaxes(tickfont=dict(size=9))

# ============================================
# INDICATOR CATEGORIES
# ============================================

INDICATOR_CATEGORIES = {
    'Output & Income': [
        'RPI', 'W875RX1', 'INDPRO', 'IPFPNSS', 'IPFINAL', 'IPCONGD',
        'IPDCONGD', 'IPNCONGD', 'IPBUSEQ', 'IPMAT', 'IPDMAT', 'IPNMAT',
        'IPMANSICS', 'IPB51222S', 'IPFUELS', 'CUMFNS'
    ],
    'Labor Market': [
        'HWI', 'HWIURATIO', 'CLF16OV', 'CE16OV', 'UNRATE', 'UEMPMEAN',
        'UEMPLT5', 'UEMP5TO14', 'UEMP15OV', 'UEMP15T26', 'UEMP27OV',
        'CLAIMSx', 'PAYEMS', 'USGOOD', 'CES1021000001', 'USCONS',
        'MANEMP', 'DMANEMP', 'NDMANEMP', 'SRVPRD', 'USTPU', 'USWTRADE',
        'USTRADE', 'USFIRE', 'USGOVT', 'CES0600000007', 'AWOTMAN',
        'AWHMAN', 'CES0600000008', 'CES2000000008', 'CES3000000008'
    ],
    'Housing': [
        'HOUST', 'HOUSTNE', 'HOUSTMW', 'HOUSTS', 'HOUSTW',
        'PERMIT', 'PERMITNE', 'PERMITMW', 'PERMITS', 'PERMITW'
    ],
    'Consumption, Orders & Inventories': [
        'DPCERA3M086SBEA', 'CMRMTSPLx', 'RETAILx', 'ACOGNO',
        'AMDMNOx', 'ANDENOx', 'AMDMUOx', 'BUSINVx', 'ISRATIOx', 'UMCSENTx'
    ],
    'Money & Credit': [
        'M1SL', 'M2SL', 'M2REAL', 'BOGMBASE', 'TOTRESNS', 'NONBORRES',
        'BUSLOANS', 'REALLN', 'NONREVSL', 'CONSPI', 'DTCOLNVHFNM',
        'DTCTHFNM', 'INVEST'
    ],
    'Interest & Exchange Rates': [
        'FEDFUNDS', 'CP3Mx', 'TB3MS', 'TB6MS', 'GS1', 'GS5', 'GS10',
        'AAA', 'BAA', 'COMPAPFFx', 'TB3SMFFM', 'TB6SMFFM', 'T1YFFM',
        'T5YFFM', 'T10YFFM', 'AAAFFM', 'BAAFFM', 'TWEXAFEGSMTHx',
        'EXSZUSx', 'EXJPUSx', 'EXUSUKx', 'EXCAUSx'
    ],
    'Prices': [
        'WPSFD49207', 'WPSFD49502', 'WPSID61', 'WPSID62', 'OILPRICEx',
        'PPICMM', 'CPIAUCSL', 'CPIAPPSL', 'CPITRNSL', 'CPIMEDSL',
        'CUSR0000SAC', 'CUSR0000SAD', 'CUSR0000SAS', 'CPIULFSL',
        'CUSR0000SA0L2', 'CUSR0000SA0L5', 'PCEPI', 'DDURRG3M086SBEA',
        'DNDGRG3M086SBEA', 'DSERRG3M086SBEA'
    ],
    'Stock Market': [
        'S&P 500', 'S&P div yield', 'S&P PE ratio'
    ]
}

DFM_DEFAULT_INDICATORS = ['PAYEMS', 'INDPRO', 'CPIAUCSL', 'GS10']

indicators = list(df_fred_raw.columns)

# Create grouped dropdown options
dropdown_options = []

for category in INDICATOR_CATEGORIES.keys():
    dropdown_options.append({
        'label': f'━━━ {category.upper()} ━━━',
        'value': f'CATEGORY_{category}',
        'disabled': False
    })

all_indicators_in_categories = []
for cat_indicators in INDICATOR_CATEGORIES.values():
    all_indicators_in_categories.extend(cat_indicators)

for ind in sorted(indicators):
    if ind in all_indicators_in_categories:
        dropdown_options.append({
            'label': ind,
            'value': ind
        })

# ============================================
# STYLES
# ============================================

PRIMARY_COLOR = "#071321"
SECONDARY_COLOR = "#8197AC"
Text = "#242223"

HEADER_STYLE = {
    "padding": "18px 24px",
    "background": "#8197AC",
    "color": "#FFFFFF"
}

SUBHEADER_STYLE = {"margin": "8px 0 0 0", "fontSize": "14px", "opacity": 0.8}

PAGE_STYLE = {
    "fontFamily": "'Playfair Display', serif",
    "background": "#F9FAFB",
    "minHeight": "100vh",
    "color": PRIMARY_COLOR
}

CONTENT_STYLE = {"padding": "18px 24px"}

CARD_STYLE = {
    "background": "white",
    "borderRadius": "12px",
    "padding": "16px",
    "boxShadow": "0 1px 2px rgba(0,0,0,0.08)",
    "color": Text
}

# ============================================
# CREATE DASH APP
# ============================================

app = dash.Dash(__name__)
server = app.server  # Expose Flask server for deployment

app.title = "GDP Nowcasting Dashboard"

app.layout = html.Div([
    # Header
    html.Div([
        html.H1("GDP Nowcasting Dashboard", style={"margin": 0}),
        html.P(f"Interactive Time Series Exploration • {len(indicators)} Economic Indicators • {df_fred_raw.index.min().strftime('%Y-%m')} to {df_fred_raw.index.max().strftime('%Y-%m')}",
               style=SUBHEADER_STYLE)
    ], style=HEADER_STYLE),

    # Tabs
    dcc.Tabs(
        colors={
            "background": "#FFFFFF",
            "border": "#E5E7EB",
            "primary": PRIMARY_COLOR
        },
        children=[
            dcc.Tab(
                label="Overview",
                selected_style={"borderTop": f"4px solid {PRIMARY_COLOR}", "color": PRIMARY_COLOR},
                children=[
                    html.Div([
                        html.Div([
                            html.Div([
                                dcc.Markdown(OVERVIEW_TEXT)
                            ], style={'width': '85%', 'display': 'inline-block', 'paddingRight': '20px', 'verticalAlign': 'top'}),
                        ], style={**CARD_STYLE, "marginBottom": "20px"}),

                        html.Div([
                            html.Div([
                                html.Label("Select Indicators or Category:",
                                          style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                                html.P("Click a category header (━━━) to select all indicators in that group. Default shows key DFM predictors.",
                                      style={"fontSize": "12px", "color": "#7f8c8d", "marginBottom": "8px"}),
                                dcc.Dropdown(
                                    id='indicator-dropdown',
                                    options=dropdown_options,
                                    value=DFM_DEFAULT_INDICATORS,
                                    multi=True,
                                    style={'width': '100%'}
                                )
                            ], style={'width': '65%', 'display': 'inline-block', 'paddingRight': '20px', 'verticalAlign': 'top'}),

                            html.Div([
                                html.Label("Data Type:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                                dcc.RadioItems(
                                    id='data-type-radio',
                                    options=[
                                        {'label': ' Stationary (Transformed)', 'value': 'stationary'},
                                        {'label': ' Raw', 'value': 'raw'}
                                    ],
                                    value='stationary'
                                ),
                                html.Br(),
                                html.Label("Normalization:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                                dcc.Checklist(
                                    id='zscore-check',
                                    options=[
                                        {'label': ' Z-score normalize', 'value': 'zscore'}
                                    ],
                                    value=[]
                                ),
                                html.P("Standardize to compare movements",
                                      style={"fontSize": "11px", "color": "#95a5a6", "marginTop": "4px"}),
                                html.Br(),
                                html.Label("Include GDP:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                                dcc.Checklist(
                                    id='gdp-overlay-check',
                                    options=[
                                        {'label': ' Show GDP', 'value': 'show_gdp', 'disabled': not has_gdp}
                                    ],
                                    value=[]
                                ),
                                html.P("GDP can be viewed alone or with indicators" if has_gdp else "GDP data not available",
                                      style={"fontSize": "11px", "color": "#95a5a6", "marginTop": "4px"})
                            ], style={'width': '30%', 'display': 'inline-block', 'verticalAlign': 'top'})
                        ], style={**CARD_STYLE, "marginBottom": "20px"}),

                        html.Div([
                            dcc.Loading(
                                dcc.Graph(id='timeseries-plot', style={'height': '600px'})
                            )
                        ], style=CARD_STYLE),

                    ], style=CONTENT_STYLE)
                ]
            ),

            dcc.Tab(
                label="Models",
                selected_style={"borderTop": f"4px solid {PRIMARY_COLOR}", "color": PRIMARY_COLOR},
                children=[
                    html.Div([
                        html.Div([
                            html.Div([
                                dcc.Markdown(Models1_TEXT)
                            ], style={'width': '85%', 'display': 'inline-block', 'paddingRight': '20px', 'verticalAlign': 'top'}),
                        ], style={**CARD_STYLE, "marginBottom": "20px"}),

                        html.Div([
                            html.Div([
                                dcc.Markdown(Models2_TEXT)
                            ], style={'width': '85%', 'display': 'inline-block', 'paddingRight': '20px', 'verticalAlign': 'top'}),

                            html.Div([
                                html.Label("Correlations Bar Chart",
                                          style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                                dcc.Graph(id='gdp-corr-bar', figure=corr_bar_fig,
                                          style={'height': '350px'})
                            ], style={'width': '48%', 'display': 'inline-block', 'paddingRight': '2%', 'verticalAlign': 'top'}),

                            html.Div([
                                html.Label("Correlations Heatmap",
                                          style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                                dcc.Graph(id='corr-heatmap', figure=heatmap_gdp_fig,
                                          style={'height': '350px'})
                            ], style={'width': '28%', 'display': 'inline-block', 'paddingLeft': '2%', 'verticalAlign': 'top'}),
                        ], style={**CARD_STYLE, "marginBottom": "20px"}),

                        html.Div([
                            html.Div([
                                dcc.Markdown(Models3_TEXT)
                            ], style={'width': '85%', 'display': 'inline-block', 'paddingRight': '20px', 'verticalAlign': 'top'}),
                            html.Div([
                                html.Label("Correlation Limitations",
                                          style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                                dcc.Graph(id="corr-vs-predictive", figure=fig)
                            ], style={'width': '95%', 'display': 'inline-block', 'paddingRight': '20px', 'verticalAlign': 'top'}),
                        ], style={**CARD_STYLE, "marginBottom": "20px"}),

                    ], style=CONTENT_STYLE)
                ]
            ),

            dcc.Tab(
                label="Training",
                selected_style={"borderTop": f"4px solid {PRIMARY_COLOR}", "color": PRIMARY_COLOR},
                children=[
                    html.Div([
                        html.Div([
                            html.Div([
                                dcc.Markdown(TRAINING_TEXT)
                            ], style={'width': '85%', 'display': 'inline-block', 'paddingRight': '20px', 'verticalAlign': 'top'}),
                        ], style={**CARD_STYLE, "marginBottom": "20px"}),
                        html.Div([
                            html.Div([
                                html.Label("Input Sequences: Info-sets and Sequence Length",
                                          style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                                html.H4("8 Month (Minimum) Input Sequences: All 3 info-sets"),
                                html.Iframe(
                                    srcDoc=open('training_seq_2015Q3_lookbacl_8.html', 'r').read(),
                                    style={'width': '100%', 'height': '950px', 'border': 'none'}
                                ),
                                html.Label("48 Month (Maximum) Input Sequences: All 3 info-sets",
                                           style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                                html.Iframe(
                                    srcDoc=open('training_seq_2015Q3_lookbacl_48.html', 'r').read(),
                                    style={'width': '100%', 'height': '950px', 'border': 'none'}
                                ),
                            ], style={'width': '100%', 'display': 'inline-block', 'paddingRight': '20px', 'verticalAlign': 'top'}),
                        ], style={**CARD_STYLE, "marginBottom": "20px"}),

                    ], style=CONTENT_STYLE)
                ]
            ),
            dcc.Tab(
                label="Model Results",
                selected_style={"borderTop": f"4px solid {PRIMARY_COLOR}", "color": PRIMARY_COLOR},
                children=[
                    html.Div([
                        html.H3("Model Results vs GDP", style={"marginTop": 0}),
                        html.Div([
                            html.Div([
                                html.Label("Benchmarks",
                                          style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                                html.H4("Eval 1: GDP vs Naive vs DFM (SOTA)"),
                                html.Iframe(
                                    srcDoc=open('dfm_pre_plot.html', 'r').read(),
                                    style={'width': '100%', 'height': '600px', 'border': 'none'}
                                ),
                            ], style={'width': '100%', 'display': 'inline-block', 'paddingRight': '20px', 'verticalAlign': 'top'}),
                            html.Div([
                                html.H4("Eval 2: GDP vs Naive vs DFM (SOTA)"),
                                html.Iframe(
                                    srcDoc=open('dfm_full_plot.html', 'r').read(),
                                    style={'width': '100%', 'height': '600px', 'border': 'none'}
                                ),
                            ], style={'width': '100%', 'display': 'inline-block', 'paddingRight': '20px', 'verticalAlign': 'top'}),

                        ], style={**CARD_STYLE, "marginBottom": "20px"}),

                        html.Div([
                            html.Div([
                                html.Label("Eval 1",
                                          style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                                html.H4("ANNs vs GDP on Eval 1"),
                                html.Iframe(
                                    srcDoc=open('best_all_models_pre.html', 'r').read(),
                                    style={'width': '100%', 'height': '600px', 'border': 'none'}
                                ),

                            ], style={'width': '100%', 'display': 'inline-block', 'paddingRight': '20px', 'verticalAlign': 'top'}),
                        ], style={**CARD_STYLE, "marginBottom": "20px"}),

                        html.Div([
                            html.Div([
                                html.Label("Eval 2",
                                          style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                                html.H4("Table 4: ANNs vs GDP on Eval 2"),
                                html.Iframe(
                                    srcDoc=open('best_all_models_FULL.html', 'r').read(),
                                    style={'width': '100%', 'height': '600px', 'border': 'none'}
                                ),

                            ], style={'width': '100%', 'display': 'inline-block', 'paddingRight': '20px', 'verticalAlign': 'top'}),
                        ], style={**CARD_STYLE, "marginBottom": "20px"}),

                        html.Div([
                            html.Div([
                                html.H4("Table 1: Relative Performance (Eval 1)"),
                                html.Iframe(
                                    srcDoc=open('eval_table_PRE.html', 'r').read(),
                                    style={'width': '100%', 'height': '600px', 'border': 'none'}
                                ),
                            ], style={'width': '48%', 'display': 'inline-block', 'verticalAlign': 'top'}),

                            html.Div([
                                html.H4("Table 2: Relative Performance (Eval 2)"),
                                html.Iframe(
                                    srcDoc=open('eval_table_FULL.html', 'r').read(),
                                    style={'width': '100%', 'height': '600px', 'border': 'none'}
                                ),
                            ], style={'width': '48%', 'display': 'inline-block', 'marginLeft': '2%', 'verticalAlign': 'top'}),

                        ], style={**CARD_STYLE, "marginBottom": "20px"}),
                    ], style=CONTENT_STYLE)
                ]
            ),
        ]
    )
], style=PAGE_STYLE)

# ============================================
# CALLBACKS
# ============================================

@app.callback(
    Output('indicator-dropdown', 'value'),
    Input('indicator-dropdown', 'value'),
    State('indicator-dropdown', 'value'),
    prevent_initial_call=True
)
def handle_category_selection(selected_values, current_values):
    if not selected_values:
        return []

    new_selections = []
    categories_to_expand = []

    for value in selected_values:
        if value.startswith('CATEGORY_'):
            category_name = value.replace('CATEGORY_', '')
            categories_to_expand.append(category_name)
        else:
            new_selections.append(value)

    if categories_to_expand:
        for category in categories_to_expand:
            if category in INDICATOR_CATEGORIES:
                new_selections.extend(INDICATOR_CATEGORIES[category])

        seen = set()
        unique_selections = []
        for item in new_selections:
            if item not in seen:
                seen.add(item)
                unique_selections.append(item)

        return unique_selections

    return selected_values

@app.callback(
    Output('timeseries-plot', 'figure'),
    [Input('indicator-dropdown', 'value'),
     Input('data-type-radio', 'value'),
     Input('zscore-check', 'value'),
     Input('gdp-overlay-check', 'value')]
)
def update_timeseries_plot(selected_indicators, data_type, zscore_options, gdp_options):
    if data_type == 'stationary':
        df = df_all.copy()
        gdp_col = 'GDP_qoq'
    else:
        df = df_fred_raw.join(df_gdp_raw_monthly, how='inner')
        gdp_col = df_gdp_raw_monthly.columns[0]

    fig = go.Figure()

    show_gdp = 'show_gdp' in gdp_options if gdp_options else False

    if not selected_indicators and not show_gdp:
        fig.update_layout(
            title="Please select indicators or enable GDP display",
            xaxis_title="Date",
            yaxis_title="Value",
            template="plotly_white",
            height=600
        )
        return fig

    apply_zscore = 'zscore' in zscore_options if zscore_options else False

    if selected_indicators:
        for indicator in selected_indicators:
            if indicator in df.columns and indicator != gdp_col:
                y_data = df[indicator].dropna()

                if apply_zscore and len(y_data) > 1:
                    y_data = (y_data - y_data.mean()) / y_data.std()

                fig.add_trace(go.Scatter(
                    x=y_data.index,
                    y=y_data.values,
                    mode='lines',
                    name=indicator,
                    line=dict(width=1.5),
                    hovertemplate='<b>%{fullData.name}</b><br>' +
                                  'Date: %{x|%Y-%m-%d}<br>' +
                                  'Value: %{y:.4f}<br>' +
                                  '<extra></extra>'
                ))

    if show_gdp and gdp_col in df.columns:
        y_data = df[gdp_col].dropna()

        if apply_zscore and len(y_data) > 1:
            y_data = (y_data - y_data.mean()) / y_data.std()

        fig.add_trace(go.Scatter(
            x=y_data.index,
            y=y_data.values,
            mode='lines',
            name='GDP Growth',
            line=dict(width=2.5, color='red'),
            hovertemplate='<b>GDP Growth</b><br>' +
                          'Date: %{x|%Y-%m-%d}<br>' +
                          'Value: %{y:.4f}<br>' +
                          '<extra></extra>'
        ))

    title_parts = []
    if selected_indicators:
        title_parts.append(f"{len(selected_indicators)} Indicator{'s' if len(selected_indicators) > 1 else ''}")
    if show_gdp:
        title_parts.append("GDP Growth")

    title = " + ".join(title_parts) if title_parts else "Time Series"

    if apply_zscore:
        title += " (Z-score Normalized)"

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Z-score" if apply_zscore else "Value",
        template="plotly_white",
        hovermode='x unified',
        height=600,
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02
        ),
        margin=dict(r=150),
        xaxis=dict(
            rangeselector=dict(
                buttons=[
                    dict(count=1, label="1Y", step="year", stepmode="backward"),
                    dict(count=5, label="5Y", step="year", stepmode="backward"),
                    dict(count=10, label="10Y", step="year", stepmode="backward"),
                    dict(step="all", label="All")
                ]
            ),
            rangeslider=dict(visible=True),
            type="date"
        )
    )
    return fig

# ============================================
# RUN SERVER
# ============================================

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=8050)
