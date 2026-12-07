"""Dashboard VN_AQI 34 tỉnh thành: bản đồ, xếp hạng, chi tiết, thời tiết và dự báo 24 giờ."""

import dash
from dash import dcc, html, Input, Output, State, callback_context
import dash_bootstrap_components as dbc
import dash_leaflet as dl
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd
from urllib.parse import quote

from data_service import get_dashboard_data, get_forecast_weather
from aqi_utils import AQI_LEVELS, aqi_category
from forecast_service import get_forecast, model_status
from weather_forecast_client import PARAM_LABELS

app = dash.Dash(
    __name__,
    external_stylesheets=[
        dbc.themes.BOOTSTRAP,
        "https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&display=swap",
    ],
    title="AQI Việt Nam",
)
server = app.server

VIETNAM_CENTER = [15.9, 106.0]
VIETNAM_ZOOM = 5.5
VN_TZ = "Asia/Ho_Chi_Minh"  # dữ liệu lưu theo UTC
MAP_HEIGHT = "560px"
GRAPH_HOURS = 96
FONT_FAMILY = '"Be Vietnam Pro", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'
WEEKDAYS_VN = ["T2", "T3", "T4", "T5", "T6", "T7", "CN"]
WHO_PM25_ANNUAL = 5.0  # µg/m³, WHO 2021

# Tile Esri, không cần API key
ESRI_BASE = "https://server.arcgisonline.com/ArcGIS/rest/services/{}/MapServer/tile/{{z}}/{{y}}/{{x}}"
TILE_LAYERS = [
    ("Nền xám", "Canvas/World_Light_Gray_Base", True),
    ("Bản đồ đường phố", "World_Street_Map", False),
]
TILE_ATTRIBUTION = "Tiles &copy; Esri"

POLLUTANTS = [
    # (cột nồng độ, cột AQI thành phần, tên hiển thị, mô tả)
    ("pm2_5", "aqi_pm25_h", ("PM", "2.5"), "Bụi mịn (≤ 2,5 µm)"),
    ("pm10", "aqi_pm10_h", ("PM", "10"), "Bụi thô (≤ 10 µm)"),
    ("o3", "aqi_o3_h", ("O", "3"), "Ôzôn"),
    ("no2", "aqi_no2_h", ("NO", "2"), "Nitơ điôxít"),
    ("so2", "aqi_so2_h", ("SO", "2"), "Lưu huỳnh điôxít"),
    ("co", "aqi_co_h", ("CO", ""), "Cacbon monoxit"),
]
DOMINANT_KEY = {"PM2.5": "pm2_5", "PM10": "pm10", "O3": "o3", "NO2": "no2", "SO2": "so2", "CO": "co"}

# Khuyến nghị sức khoẻ theo mức AQI (QĐ 1459/QĐ-TCMT)
HEALTH_ADVICE = {
    "Tốt": "Chất lượng không khí tốt, không ảnh hưởng tới sức khỏe — thoải mái hoạt động ngoài trời.",
    "Trung bình": "Chất lượng không khí chấp nhận được; người nhạy cảm nên theo dõi các triệu chứng "
                  "như ho, khó thở.",
    "Kém": "Người nhạy cảm (người già, trẻ em, người có bệnh hô hấp/tim mạch) nên hạn chế hoạt động "
           "ngoài trời; người bình thường có thể bắt đầu bị ảnh hưởng.",
    "Xấu": "Mọi người nên hạn chế ra ngoài; người nhạy cảm nên tránh hoạt động ngoài trời và đeo "
           "khẩu trang chống bụi mịn khi bắt buộc phải ra ngoài.",
    "Rất xấu": "Mọi người hạn chế tối đa ra ngoài; người nhạy cảm nên ở trong nhà, đóng cửa và dùng "
               "máy lọc không khí nếu có.",
    "Nguy hại": "Mọi người nên ở trong nhà, đóng kín cửa và tránh mọi hoạt động ngoài trời.",
}


def to_vn(ts_series: pd.Series) -> pd.Series:
    return ts_series.dt.tz_convert(VN_TZ).dt.tz_localize(None)


def fmt_vn(ts, fmt: str = "%H:%M %d/%m/%Y") -> str:
    return pd.Timestamp(ts).tz_convert(VN_TZ).strftime(fmt)


def text_color_for(aqi: float) -> str:
    return "#1f2328" if aqi < 150 else "#ffffff"


def display_name(row) -> str:
    return f"{row['province']} (giả lập)" if row.get("is_simulated", False) else row["province"]


def tint(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def aqi_chip(aqi, size: str = "md"):
    if aqi is None or pd.isna(aqi):
        return html.Span("—", className=f"aqi-chip aqi-chip--{size} aqi-chip--empty")
    _, color = aqi_category(aqi)
    return html.Span(f"{aqi:.0f}", className=f"aqi-chip aqi-chip--{size}",
                     style={"backgroundColor": color, "color": text_color_for(aqi)})


# ==== Icon SVG ====

def _svg_src(body: str) -> str:
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">{body}</svg>'
    return "data:image/svg+xml;utf8," + quote(svg)


_SUN = ('<circle cx="12" cy="12" r="4.6" fill="#F5B400"/><g stroke="#F5B400" stroke-width="2" '
        'stroke-linecap="round"><path d="M12 2.5v2.2M12 19.3v2.2M2.5 12h2.2M19.3 12h2.2M5.3 5.3l1.6 1.6'
        'M17.1 17.1l1.6 1.6M5.3 18.7l1.6-1.6M17.1 6.9l1.6-1.6"/></g>')
_MOON = '<path d="M19.5 14.6A7.8 7.8 0 1 1 9.4 4.5a6.3 6.3 0 0 0 10.1 10.1z" fill="#8A94A6"/>'
_CLOUD = '<path d="M7.2 19h10a4.3 4.3 0 0 0 .5-8.57A5.8 5.8 0 0 0 6.6 10 4.5 4.5 0 0 0 7.2 19z" fill="#AEB7C4"/>'
_CLOUD_FRONT = ('<path d="M8.6 20.5h9a3.7 3.7 0 0 0 .4-7.38A5 5 0 0 0 8.4 13.2a3.65 3.65 0 0 0 .2 7.3z" '
                'fill="#C2CAD5" stroke="#fff" stroke-width="1"/>')
_SMALL_SUN = ('<circle cx="9" cy="9" r="3.8" fill="#F5B400"/><g stroke="#F5B400" stroke-width="1.7" '
              'stroke-linecap="round"><path d="M9 1.8v1.6M1.8 9h1.6M3.9 3.9l1.1 1.1M14.1 3.9 13 5"/></g>')
_SMALL_MOON = '<path d="M14.5 10.8A6 6 0 1 1 7.2 3.5a4.8 4.8 0 0 0 7.3 7.3z" fill="#8A94A6"/>'
_RAIN_CLOUD = ('<path d="M7.2 15h10a4.3 4.3 0 0 0 .5-8.57A5.8 5.8 0 0 0 6.6 6 4.5 4.5 0 0 0 7.2 15z" '
               'fill="#9AA5B4"/><g stroke="#3B8BEB" stroke-width="1.8" stroke-linecap="round">'
               '<path d="M8.5 17.5 7.5 21M12.5 17.5l-1 3.5M16.5 17.5l-1 3.5"/></g>')

ICONS = {
    "sun": _svg_src(_SUN),
    "moon": _svg_src(_MOON),
    "cloud": _svg_src(_CLOUD),
    "partly-day": _svg_src(_SMALL_SUN + _CLOUD_FRONT),
    "partly-night": _svg_src(_SMALL_MOON + _CLOUD_FRONT),
    "rain": _svg_src(_RAIN_CLOUD),
    "arrow": _svg_src('<path d="M12 2.5 18 13h-4.2v8.5h-3.6V13H6z" fill="#5B6675"/>'),
    "drop": _svg_src('<path d="M12 2.8s6.3 6.8 6.3 11.4a6.3 6.3 0 0 1-12.6 0C5.7 9.6 12 2.8 12 2.8z" '
                     'fill="#4DA3FF"/>'),
}


def weather_icon_key(wx) -> str:
    if wx is None:
        return "cloud"
    day = wx.get("is_day", 1) != 0
    cloud = wx.get("cloud", np.nan)
    if wx.get("PRECTOTCORR", 0) >= 0.3:
        return "rain"
    if pd.notna(cloud) and cloud >= 75:
        return "cloud"
    if pd.notna(cloud) and cloud >= 30:
        return "partly-day" if day else "partly-night"
    return "sun" if day else "moon"


def icon(key: str, cls: str = "icon", rotate: float | None = None):
    style = {"transform": f"rotate({rotate:.0f}deg)"} if rotate is not None else None
    return html.Img(src=ICONS[key], className=cls, alt="", style=style)


def wind_arrow(wind_dir):
    # wind_dir là hướng gió thổi tới; mũi tên chỉ hướng gió thổi đi
    if wind_dir is None or pd.isna(wind_dir):
        return None
    return icon("arrow", "icon icon--sm", rotate=wind_dir + 180)


_LOGO_SVG = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="white" '
             'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
             '<path d="M3 8h10a3 3 0 1 0-3-3"/><path d="M3 12h15a3 3 0 1 1-3 3"/><path d="M3 16h7"/></svg>')
LOGO_SRC = "data:image/svg+xml;utf8," + quote(_LOGO_SVG)


# ==== Layout ====

def header_status(kind: str, text: str, strong: str | None = None):
    children = [html.Span(className=f"status-dot status-dot--{kind}"), html.Span(text)]
    if strong:
        children.append(html.Strong(strong))
    return children


def build_header():
    return html.Header(className="app-header", children=html.Div(className="app-header__inner", children=[
        html.Div(className="brand", children=[
            html.Img(src=LOGO_SRC, className="brand__logo", alt=""),
            html.Div([
                html.H1("AQI Việt Nam", className="brand__title"),
                html.P("Theo dõi, xếp hạng & dự báo chất lượng không khí 34 tỉnh/thành",
                       className="brand__subtitle"),
            ]),
        ]),
        html.Div(className="header-meta", children=[
            html.Div(header_status("loading", "Đang tải dữ liệu…"), id="last-updated-text",
                     className="status-pill"),
            html.Div("Nguồn: OpenWeather · Open-Meteo  |  Chuẩn VN_AQI (QĐ 1459/QĐ-TCMT)",
                     className="header-meta__sources"),
        ]),
    ]))


def panel(children, title=None, subtitle=None, actions=None, class_name=""):
    head = None
    if title or actions:
        head = html.Div(className="panel__head", children=[
            html.Div([
                html.H2(title, className="panel__title") if title else None,
                html.P(subtitle, className="panel__subtitle") if subtitle else None,
            ]),
            html.Div(actions, className="panel__actions") if actions else None,
        ])
    return html.Section(className=f"panel {class_name}".strip(), children=[head, *children])


def build_legend():
    return html.Div(className="legend", children=[
        html.Span(className="legend__item", children=[
            html.Span(className="legend__swatch", style={"backgroundColor": color}),
            html.Span(label, className="legend__label"),
            html.Span(f"{lo}–{hi if hi <= 500 else '500+'}", className="legend__range"),
        ])
        for lo, hi, label, color in AQI_LEVELS
    ])


def build_map():
    return dl.Map(
        center=VIETNAM_CENTER, zoom=VIETNAM_ZOOM, zoomSnap=0.25,
        style={"width": "100%", "height": MAP_HEIGHT},
        children=[
            dl.LayersControl([
                dl.BaseLayer(
                    dl.TileLayer(url=ESRI_BASE.format(service), attribution=TILE_ATTRIBUTION, maxZoom=16),
                    name=name, checked=checked,
                )
                for name, service, checked in TILE_LAYERS
            ], position="topright"),
            dl.LayerGroup(id="markers-layer"),
        ],
        id="vn-map",
    )


def build_markers(summary_df: pd.DataFrame):
    markers = []
    # Tỉnh AQI cao vẽ sau để nằm trên
    for _, row in summary_df.sort_values("aqi").iterrows():
        pin = (f'<div class="aqi-pin" style="background:{row["color"]};color:{text_color_for(row["aqi"])}">'
               f'{row["aqi"]}</div>')
        markers.append(dl.DivMarker(
            position=[row["lat"], row["lon"]],
            iconOptions={"html": pin, "className": "aqi-pin-wrap", "iconSize": [32, 22], "iconAnchor": [16, 11]},
            riseOnHover=True,
            id={"type": "province-marker", "index": row["location"]},
            children=[dl.Tooltip(f"{display_name(row)} · AQI {row['aqi']} ({row['category']})")],
        ))
    return markers


def build_overview(summary_df: pd.DataFrame):
    mean_aqi = float(summary_df["aqi"].mean())
    mean_label, _ = aqi_category(mean_aqi)
    worst, best = summary_df.iloc[0], summary_df.iloc[-1]
    n = len(summary_df)

    counts = []
    for lo, hi, label, color in AQI_LEVELS:
        c = int(((summary_df["aqi"] >= lo) & (summary_df["aqi"] <= hi)).sum())
        if c:
            counts.append((label, color, c))

    def stat(label, value_children, foot):
        return dbc.Col(html.Div(className="stat", children=[
            html.Div(label, className="stat__label"),
            html.Div(value_children, className="stat__value"),
            html.Div(foot, className="stat__foot"),
        ]), xs=12, sm=6, xl=3)

    distribution = html.Div(className="stat", children=[
        html.Div(f"Phân bố mức độ · {n} tỉnh/thành", className="stat__label"),
        html.Div(className="dist-bar", children=[
            html.Span(className="dist-bar__seg", title=f"{label}: {c} tỉnh",
                      style={"flexGrow": c, "backgroundColor": color})
            for label, color, c in counts
        ]),
        html.Div(className="dist-legend", children=[
            html.Span([html.Span(className="legend__swatch", style={"backgroundColor": color}),
                       f"{label} {c}"], className="dist-legend__item")
            for label, color, c in counts
        ]),
    ])

    return dbc.Row(class_name="g-3 mb-3", children=[
        stat("AQI trung bình toàn quốc", [aqi_chip(mean_aqi, "lg"), html.Span(mean_label, className="ms-2")],
             f"Trung bình {n} tỉnh/thành đang theo dõi"),
        stat("Ô nhiễm nhất", [aqi_chip(worst["aqi"], "lg"), html.Span(display_name(worst), className="ms-2")],
             f"{worst['category']} · chất chính {worst['dominant'] or '—'}"),
        stat("Trong lành nhất", [aqi_chip(best["aqi"], "lg"), html.Span(display_name(best), className="ms-2")],
             f"{best['category']} · chất chính {best['dominant'] or '—'}"),
        dbc.Col(distribution, xs=12, sm=6, xl=3),
    ])


def build_ranking(summary_df: pd.DataFrame, selected: str | None):
    return [
        html.Button(
            id={"type": "rank-item", "index": row["location"]},
            className="rank-item" + (" is-active" if row["location"] == selected else ""),
            n_clicks=0,
            children=[
                html.Span(row["rank"], className="rank-item__rank"),
                html.Span([
                    html.Span(display_name(row), className="rank-item__name"),
                    html.Span(f"{row['category']} · {row['dominant'] or '—'}", className="rank-item__meta"),
                ], className="rank-item__body"),
                aqi_chip(row["aqi"]),
            ],
        )
        for _, row in summary_df.iterrows()
    ]


def style_figure(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=8, b=8),
        font=dict(family=FONT_FAMILY, size=12, color="#4b5563"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified", hoverlabel=dict(font_family=FONT_FAMILY),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(showgrid=False, linecolor="#e5e7eb", ticks="outside", tickcolor="#e5e7eb",
                     tickformat="%H:%M<br>%d/%m", hoverformat="%H:%M %d/%m")
    fig.update_yaxes(gridcolor="#eef0f3", zeroline=False)
    return fig


def empty_figure(message: str, height: int = 320) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font=dict(size=13, color="#9ca3af"),
                       xref="paper", yref="paper", x=0.5, y=0.5)
    style_figure(fig, height)
    fig.update_layout(xaxis=dict(visible=False), yaxis=dict(visible=False))
    return fig


def build_detail_section():
    graph_config = {"displayModeBar": False}
    loading = "Đang tải dữ liệu…"
    return html.Div([
        html.Div(id="detail-hero", className="mb-3"),
        panel([html.Div(id="hourly-forecast")], "Dự báo theo giờ",
              "Dự báo VN_AQI 24 giờ tới (mô hình Ensemble Ridge + XGBoost) và thời tiết Open-Meteo",
              class_name="mb-3"),
        dbc.Row(class_name="g-3 mb-3", children=[
            dbc.Col(panel([dcc.Graph(id="aqi-graph", figure=empty_figure(loading), config=graph_config)],
                          "Diễn biến AQI", f"{GRAPH_HOURS} giờ qua và dự báo 24 giờ tới (giờ Việt Nam)"),
                    lg=8),
            dbc.Col(panel([html.Div(id="pollutants-panel")], "Chất ô nhiễm",
                          "Nồng độ giờ gần nhất — chấm màu theo AQI thành phần"), lg=4),
        ]),
        html.Div(id="health-note", className="mb-3"),
        dbc.Row(class_name="g-3", children=[
            dbc.Col(panel([html.Div(id="weather-now")], "Thời tiết hiện tại", "Nguồn: Open-Meteo"), lg=4),
            dbc.Col(panel([dcc.Graph(id="weather-graph", figure=empty_figure(loading), config=graph_config)],
                          "Diễn biến thời tiết", f"Nhiệt độ và độ ẩm {GRAPH_HOURS} giờ qua"), lg=8),
        ]),
    ])


app.layout = html.Div([build_header(), dbc.Container([
    html.Div(id="mock-banner"),
    dcc.Store(id="selected-location"),
    dcc.Store(id="data-version"),
    dcc.Interval(id="refresh-interval", interval=30 * 1000, n_intervals=0),

    html.Div(id="map-status"),
    html.Div(id="overview-stats"),
    dbc.Row(class_name="g-3 mb-4", children=[
        dbc.Col(panel([
            html.Div(build_map(), className="map-wrap"),
            build_legend(),
        ], "Bản đồ chất lượng không khí", "Bấm vào 1 tỉnh trên bản đồ hoặc trong bảng xếp hạng để xem chi tiết"),
            lg=8),
        dbc.Col(panel([
            html.Div(id="ranking-list", className="rank-list", style={"height": MAP_HEIGHT}),
            html.Div(id="refresh-status", className="panel__note"),
        ], "Xếp hạng tỉnh/thành", "Theo VN_AQI hiện tại, ô nhiễm nhất ở trên",
            actions=dbc.Button("Làm mới", id="force-refresh-btn", color="light", size="sm",
                               class_name="btn-refresh")),
            lg=4),
    ]),

    build_detail_section(),
    html.Footer(
        "Dữ liệu ô nhiễm: OpenWeather Air Pollution API · Thời tiết: Open-Meteo · "
        "AQI tính theo QĐ 1459/QĐ-TCMT (NowCast cho bụi).",
        className="app-footer",
    ),
], fluid=True, class_name="app-main")])


# ==== Callback ====

def effective_location(selected: str | None, summary_df: pd.DataFrame | None) -> str | None:
    """Tỉnh người dùng chọn, mặc định là tỉnh ô nhiễm nhất."""
    if summary_df is None or summary_df.empty:
        return None
    if selected and (summary_df["location"] == selected).any():
        return selected
    return summary_df.iloc[0]["location"]


@app.callback(
    Output("markers-layer", "children"),
    Output("overview-stats", "children"),
    Output("last-updated-text", "children"),
    Output("mock-banner", "children"),
    Output("map-status", "children"),
    Output("refresh-status", "children"),
    Output("data-version", "data"),
    Input("refresh-interval", "n_intervals"),
    Input("force-refresh-btn", "n_clicks"),
    State("data-version", "data"),
)
def refresh_dashboard(_n_intervals, _n_clicks, shown_version):
    force = callback_context.triggered_id == "force-refresh-btn"
    no = dash.no_update

    summary_df, _, version, is_mock = get_dashboard_data(force_refresh=force)

    if summary_df is None:
        loading = dbc.Alert([dbc.Spinner(size="sm", spinner_class_name="me-2"),
                             "Đang tải dữ liệu 34 tỉnh lần đầu (khoảng 30-60 giây)..."],
                            color="info", class_name="py-2 mb-3")
        return no, no, header_status("loading", "Đang tải dữ liệu…"), no, loading, "", no

    if force:
        return no, no, no, no, no, "Đang lấy số liệu giờ hiện tại, sẽ tự cập nhật sau khoảng 1 phút…", no

    if version == shown_version:
        return (no,) * 7

    banner = None
    n_simulated = int(summary_df["is_simulated"].sum())
    if is_mock:
        banner = dbc.Alert(
            "⚠️ Chưa cấu hình OPENWEATHER_API_KEY — đang hiển thị DỮ LIỆU GIẢ LẬP để demo giao diện.",
            color="warning", class_name="mb-3",
        )
    elif n_simulated:
        banner = dbc.Alert(
            f"⚠️ {n_simulated} tỉnh đang dùng dữ liệu giả lập do lỗi API — các tỉnh này được đánh dấu "
            "\"(giả lập)\", không có dự báo và sẽ tự chuyển về dữ liệu thật khi API hoạt động lại.",
            color="warning", class_name="mb-3",
        )

    real = summary_df[~summary_df["is_simulated"]]
    newest = fmt_vn((real if not real.empty else summary_df)["updated_at"].max(), "%H:%M · %d/%m/%Y")
    last_updated = (header_status("mock", "Dữ liệu giả lập · ", newest) if is_mock
                    else header_status("live", "Số liệu AQI lúc ", newest))

    return build_markers(summary_df), build_overview(summary_df), last_updated, banner, None, "", version


@app.callback(
    Output("ranking-list", "children"),
    Input("data-version", "data"),
    Input("selected-location", "data"),
)
def render_ranking(_version, selected):
    summary_df, _, _, _ = get_dashboard_data()
    if summary_df is None:
        return html.Div("Đang tải…", className="panel__note p-3")
    return build_ranking(summary_df, effective_location(selected, summary_df))


@app.callback(
    Output("selected-location", "data"),
    Input({"type": "province-marker", "index": dash.ALL}, "n_clicks"),
    Input({"type": "rank-item", "index": dash.ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def update_selected_location(_marker_clicks, _rank_clicks):
    # Vẽ lại marker cũng kích hoạt callback, chỉ nhận click thật
    triggered = callback_context.triggered_id
    if isinstance(triggered, dict) and callback_context.triggered[0]["value"]:
        return triggered["index"]
    return dash.no_update


def latest_valid(hist: pd.DataFrame | None):
    if hist is None or hist.empty or not hist["aqi_vn_h"].notna().any():
        return None
    return hist.dropna(subset=["aqi_vn_h"]).iloc[-1]


def current_weather(weather: pd.DataFrame | None):
    if weather is None or weather.empty:
        return None
    past = weather[weather["datetime_utc"] <= pd.Timestamp.now(tz="UTC").floor("h")]
    return None if past.empty else past.iloc[-1]


def build_detail_hero(row: pd.Series, latest, wx):
    color = row["color"]
    dominant_key = DOMINANT_KEY.get(row["dominant"])
    conc = latest.get(dominant_key) if (latest is not None and dominant_key) else None

    def wx_item(icon_el, text):
        return html.Span([icon_el, text], className="aqi-card__wx-item")

    wx_strip = []
    if wx is not None:
        wx_strip = [
            wx_item(icon(weather_icon_key(wx), "icon"), f"{wx['T2M']:.0f}°C"),
            wx_item(wind_arrow(wx.get("wind_dir")), f"{wx['WS10M']:.1f} m/s"),
            wx_item(icon("drop", "icon icon--sm"), f"{wx['RH2M']:.0f}%"),
        ]

    card = html.Div(className="aqi-card", style={"borderColor": tint(color, 0.55)}, children=[
        html.Div(className="aqi-card__top", style={"backgroundColor": tint(color, 0.22)}, children=[
            html.Div(className="aqi-card__value", style={"backgroundColor": color, "color": text_color_for(row["aqi"])},
                     children=[html.Span(row["aqi"], className="aqi-card__num"),
                               html.Span("VN_AQI", className="aqi-card__unit")]),
            html.Div(row["category"], className="aqi-card__label"),
        ]),
        html.Div(className="aqi-card__mid", style={"backgroundColor": tint(color, 0.12)}, children=[
            html.Span(["Chất ô nhiễm chính: ", html.Strong(row["dominant"] or "—")]),
            html.Span(f"{conc:.1f} µg/m³" if conc is not None and pd.notna(conc) else ""),
        ]),
        html.Div(wx_strip, className="aqi-card__wx") if wx_strip else None,
    ])

    return html.Div(className="hero", style={"background": f"linear-gradient(120deg, {tint(color, 0.16)} 0%, "
                                                          f"rgba(255,255,255,0) 70%), #fff"}, children=[
        html.Div(className="hero__text", children=[
            html.Div(["Việt Nam", html.Span("›", className="mx-2"), html.Strong(display_name(row))],
                     className="hero__crumb"),
            html.H2(f"Chất lượng không khí tại {display_name(row)}", className="hero__title"),
            html.P(f"Chỉ số VN_AQI và nồng độ chất ô nhiễm · số liệu lúc "
                   f"{fmt_vn(row['updated_at'], '%H:%M, %d/%m/%Y')} (giờ VN)", className="hero__sub"),
        ]),
        card,
    ])


def _hour_col(time_label, aqi, wx, is_now=False):
    children = [html.Div(time_label, className="hour-col__time"), aqi_chip(aqi, "sm")]
    if wx is not None:
        children += [
            icon(weather_icon_key(wx), "icon icon--lg"),
            html.Div(f"{wx['T2M']:.0f}°", className="hour-col__temp"),
            html.Div([wind_arrow(wx.get("wind_dir")), html.Span(f"{wx['WS10M']:.0f}")],
                     className="hour-col__wind", title=f"Gió {wx['WS10M']:.1f} m/s"),
            html.Div("m/s", className="hour-col__unit"),
            html.Div([icon("drop", "icon icon--xs"), f"{wx['RH2M']:.0f}%"], className="hour-col__rh"),
        ]
        if wx.get("PRECTOTCORR", 0) >= 0.1:
            children.append(html.Div(f"{wx['PRECTOTCORR']:.1f} mm", className="hour-col__rain"))
    return html.Div(children, className="hour-col" + (" is-now" if is_now else ""))


def build_hourly_forecast(row: pd.Series, fc: dict | None, weather: pd.DataFrame | None, is_mock: bool):
    wx_by_time = {} if weather is None or weather.empty else {
        t: r for t, r in zip(weather["datetime_utc"], weather.to_dict("records"))}

    if fc is None or "error" in fc:
        message = "Chưa thể dự báo" + (f": {fc['error']}" if fc else "") + "."
        start = pd.Timestamp.now(tz="UTC").floor("h")
        times = pd.date_range(start + pd.Timedelta(hours=1), periods=24, freq="h")
        values = [None] * 24
        anchor = start
        alerts = [dbc.Alert(message, color="warning", class_name="py-2 small mb-3")]
    else:
        times, values, anchor = fc["times"], list(fc["aqi"]), pd.Timestamp(fc["anchor_time"])
        alerts = []

    cols = [_hour_col("Hiện tại", row["aqi"], wx_by_time.get(anchor) or wx_by_time.get(
        pd.Timestamp.now(tz="UTC").floor("h")), is_now=True)]
    prev_day = pd.Timestamp(anchor).tz_convert(VN_TZ).date()
    for t, v in zip(times, values):
        t_vn = pd.Timestamp(t).tz_convert(VN_TZ)
        if t_vn.date() != prev_day:
            cols.append(html.Div([html.Span(WEEKDAYS_VN[t_vn.dayofweek]), html.Span(f"{t_vn:%d/%m}")],
                                 className="hour-day"))
            prev_day = t_vn.date()
        cols.append(_hour_col(f"{t_vn:%H}:00", v, wx_by_time.get(pd.Timestamp(t))))

    strip = html.Div(cols, className="hour-strip")
    if fc is None or "error" in fc:
        return html.Div([*alerts, strip])

    i_max = int(np.argmax(fc["aqi"]))
    peak = fc["aqi"][i_max]
    peak_label, _ = aqi_category(peak)
    meta = fc["meta"]
    lo_q, hi_q = meta["interval"]
    mae = meta["val_mae"]
    age_h = (pd.Timestamp.now(tz="UTC") - fc["anchor_time"]).total_seconds() / 3600
    if is_mock:
        alerts.append(dbc.Alert("Đang dùng dữ liệu giả lập — dự báo chỉ để demo giao diện.",
                                color="warning", class_name="py-2 small mb-3"))
    if age_h > 3:
        alerts.append(dbc.Alert(f"Số liệu AQI đầu vào đã cũ {age_h:.0f} giờ — dự báo có thể kém chính xác.",
                                color="warning", class_name="py-2 small mb-3"))

    pct = int(round((hi_q - lo_q) * 100))
    notes = [
        f"Dự báo bắt đầu từ số liệu AQI lúc {fmt_vn(fc['anchor_time'])} (giờ VN). Khoảng dự báo {pct}%: "
        f"AQI thực tế rơi vào khoảng này khoảng {pct}% số lần khi kiểm định — khoảng rộng dần theo thời gian.",
        f"Mô hình huấn luyện đến {fmt_vn(meta['trained_until'])}. Sai số kiểm định (MAE) "
        f"{mae['ensemble']:.1f} so với {mae['persistence']:.1f} nếu chỉ giữ nguyên AQI hiện tại.",
        "Khí tượng 24 giờ tới lấy từ dự báo Open-Meteo, trong khi mô hình học từ số liệu NASA POWER, "
        "nên sai số thực tế có thể cao hơn sai số kiểm định.",
    ]
    summary = html.Div(className="forecast-summary", children=[
        html.Span("Cao nhất 24 giờ tới:"),
        aqi_chip(peak, "sm"),
        html.Strong(peak_label),
        html.Span(f"lúc {fc['times'][i_max].tz_convert(VN_TZ):%H:%M %d/%m}", className="text-muted"),
        html.Span(f"· khoảng {fc['lo'][i_max]:.0f}–{fc['hi'][i_max]:.0f}", className="text-muted"),
    ])
    details = html.Details(className="model-notes", children=[
        html.Summary("Về mô hình dự báo"),
        html.Ul([html.Li(n) for n in notes]),
    ])
    return html.Div([*alerts, summary, strip, details])


def build_pollutants(latest, dominant: str | None):
    if latest is None:
        return html.Div("Chưa có số liệu chất ô nhiễm.", className="panel__note")
    tiles = []
    for col, aqi_col, (name, sub), desc in POLLUTANTS:
        conc, sub_aqi = latest.get(col), latest.get(aqi_col)
        _, color = aqi_category(sub_aqi) if pd.notna(sub_aqi) else (None, "#d1d5db")
        is_main = DOMINANT_KEY.get(dominant) == col
        tiles.append(html.Div(className="pollutant" + (" is-main" if is_main else ""), children=[
            html.Div([
                html.Span([name, html.Sub(sub) if sub else None], className="pollutant__name"),
                html.Span("Chính", className="pollutant__tag") if is_main else None,
            ], className="pollutant__head"),
            html.Div(desc, className="pollutant__desc"),
            html.Div([
                html.Span(className="pollutant__dot", style={"backgroundColor": color}),
                html.Strong(f"{conc:.1f}" if pd.notna(conc) else "—"),
                html.Span(" µg/m³", className="pollutant__unit"),
            ], className="pollutant__value",
                title=f"AQI thành phần: {sub_aqi:.0f}" if pd.notna(sub_aqi) else None),
        ]))
    return html.Div(tiles, className="pollutant-grid")


def build_health_note(row: pd.Series, latest):
    _, color = aqi_category(row["aqi"])
    parts = [html.Strong(f"{row['category']}: "), HEALTH_ADVICE.get(row["category"], "")]
    pm25 = latest.get("pm2_5") if latest is not None else None
    if pm25 is not None and pd.notna(pm25) and pm25 > WHO_PM25_ANNUAL:
        parts += [html.Br(), "Nồng độ PM2.5 hiện gấp ",
                  html.Strong(f"{pm25 / WHO_PM25_ANNUAL:.1f} lần", style={"color": "#c2410c"}),
                  f" giá trị hướng dẫn trung bình năm của WHO ({WHO_PM25_ANNUAL:.0f} µg/m³)."]
    return html.Div(className="health-note", style={"borderLeftColor": color, "backgroundColor": tint(color, 0.10)},
                    children=[html.Span("!", className="health-note__icon", style={"backgroundColor": color,
                                                                                   "color": text_color_for(row["aqi"])}),
                              html.Div(parts)])


def build_weather_now(wx):
    if wx is None:
        return html.Div("Chưa có dữ liệu thời tiết Open-Meteo cho giờ hiện tại (đang tải hoặc API lỗi).",
                        className="panel__note")
    tiles = []
    for param, (label, unit) in PARAM_LABELS.items():
        val = wx.get(param)
        tiles.append(html.Div(className="wx-tile", children=[
            html.Div(label, className="wx-tile__label"),
            html.Div([html.Strong(f"{val:.1f}" if pd.notna(val) else "—"),
                      html.Span(f" {unit}", className="wx-tile__unit")], className="wx-tile__value"),
        ]))
    return html.Div([
        html.Div([icon(weather_icon_key(wx), "icon icon--xl"),
                  html.Div([html.Div(f"{wx['T2M']:.0f}°C", className="wx-now__temp"),
                            html.Div(f"lúc {fmt_vn(wx['datetime_utc'], '%H:%M %d/%m')} (giờ VN)",
                                     className="wx-now__time")])],
                 className="wx-now"),
        html.Div(tiles, className="wx-grid"),
    ])


def build_aqi_figure(hist: pd.DataFrame | None, fc: dict | None = None) -> go.Figure:
    if hist is None or not hist["aqi_vn_h"].notna().any():
        return empty_figure("Không có dữ liệu AQI")
    hist = hist.tail(GRAPH_HOURS)
    colors = [aqi_category(v)[1] for v in hist["aqi_vn_h"]]
    fig = go.Figure(go.Bar(
        x=to_vn(hist["datetime_utc"]), y=hist["aqi_vn_h"], name="AQI thực tế",
        marker=dict(color=colors, line=dict(width=0)),
        hovertemplate="AQI %{y:.0f}<extra></extra>",
    ))
    if fc and "error" not in fc:
        x0 = pd.Timestamp(fc["anchor_time"]).tz_convert(VN_TZ).tz_localize(None)
        xf = [x0] + list(fc["times"].tz_convert(VN_TZ).tz_localize(None))
        a0 = fc["aqi_now"]
        fig.add_trace(go.Scatter(x=xf, y=[a0] + list(fc["hi"]), mode="lines", line=dict(width=0),
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=xf, y=[a0] + list(fc["lo"]), mode="lines", line=dict(width=0),
                                 fill="tonexty", fillcolor="rgba(37,99,235,0.12)",
                                 name="Khoảng dự báo", hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=xf, y=[a0] + list(fc["aqi"]), mode="lines+markers", name="Dự báo",
            line=dict(color="#2563eb", width=2, dash="dot"),
            marker=dict(size=6, color=[aqi_category(v)[1] for v in [a0] + list(fc["aqi"])],
                        line=dict(color="#2563eb", width=1)),
            hovertemplate="Dự báo %{y:.0f}<extra></extra>",
        ))
        fig.add_vline(x=x0, line=dict(color="#9ca3af", dash="dot", width=1))
        fig.add_annotation(x=x0, y=1, yref="paper", text="Hiện tại", showarrow=False,
                           yanchor="bottom", xanchor="left", font=dict(size=11, color="#6b7280"))
    style_figure(fig, 330)
    fig.update_layout(bargap=0.15, margin=dict(t=30))
    fig.update_yaxes(title_text="VN_AQI", rangemode="tozero")
    return fig


def build_weather_figure(weather: pd.DataFrame | None) -> go.Figure:
    if weather is None or weather.empty:
        return empty_figure("Không có dữ liệu thời tiết Open-Meteo")
    now = pd.Timestamp.now(tz="UTC").floor("h")
    weather = weather[weather["datetime_utc"] <= now].tail(GRAPH_HOURS)
    if weather.empty:
        return empty_figure("Chưa có dữ liệu thời tiết Open-Meteo cho các giờ đã qua")
    x = to_vn(weather["datetime_utc"])
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=x, y=weather["T2M"], name="Nhiệt độ (°C)", mode="lines",
                             line=dict(color="#ea580c", width=2), fill="tozeroy",
                             fillcolor="rgba(234,88,12,0.06)", hovertemplate="%{y:.1f} °C"),
                  secondary_y=False)
    fig.add_trace(go.Scatter(x=x, y=weather["RH2M"], name="Độ ẩm (%)", mode="lines",
                             line=dict(color="#2563eb", width=1.5, dash="dot"), hovertemplate="%{y:.0f} %"),
                  secondary_y=True)
    style_figure(fig, 300)
    fig.update_layout(margin=dict(t=30))
    t_min, t_max = weather["T2M"].min(), weather["T2M"].max()
    fig.update_yaxes(title_text="°C", range=[t_min - 2, t_max + 2], secondary_y=False)
    fig.update_yaxes(title_text="%", range=[0, 100], tickvals=[0, 25, 50, 75, 100], showgrid=False,
                     secondary_y=True)
    return fig


@app.callback(
    Output("detail-hero", "children"),
    Output("hourly-forecast", "children"),
    Output("aqi-graph", "figure"),
    Output("pollutants-panel", "children"),
    Output("health-note", "children"),
    Output("weather-now", "children"),
    Output("weather-graph", "figure"),
    Input("selected-location", "data"),
    Input("data-version", "data"),
    prevent_initial_call=True,
)
def update_detail(selected, _version):
    summary_df, history_by_location, version, is_mock = get_dashboard_data()
    location_name = effective_location(selected, summary_df)
    if location_name is None:
        return (dash.no_update,) * 7

    row = summary_df[summary_df["location"] == location_name].iloc[0]
    history = history_by_location.get(location_name)
    fc_weather = get_forecast_weather(location_name)
    if row["is_simulated"]:
        fc = {"error": "Tỉnh đang dùng dữ liệu giả lập do lỗi API OpenWeather"}
    else:
        fc = get_forecast(location_name, history, fc_weather,
                          cache_key=(version, None if fc_weather is None else len(fc_weather)), log=not is_mock)
    latest = latest_valid(history)
    wx = current_weather(fc_weather)

    return (
        build_detail_hero(row, latest, wx),
        build_hourly_forecast(row, fc, fc_weather, is_mock),
        build_aqi_figure(history, fc),
        build_pollutants(latest, row["dominant"]),
        build_health_note(row, latest),
        build_weather_now(wx),
        build_weather_figure(fc_weather),
    )


if __name__ == "__main__":
    status = model_status()
    print("[forecast] Mô hình:", status["info"] or status["error"])
    app.run(debug=False, host="127.0.0.1", port=8050)
