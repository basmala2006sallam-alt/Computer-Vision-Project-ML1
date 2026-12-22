"""PetVision AI — Main Streamlit entry point (6-page light-theme academic GUI).

Launch from repository root:
    python -m streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from gui import (
    classical,
    classification,
    comparison,
    instance,
    overview,
    semantic,
)
from gui.config import APP_NAME, APP_SUBTITLE, COURSE, NAV_PAGES, TEAM
from gui.inference import get_device_info
from gui.styles import inject_styles


st.set_page_config(
    page_title=f"{APP_NAME} — {APP_SUBTITLE}",
    page_icon=":material/pets:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    inject_styles()

    if "pv_page" not in st.session_state:
        st.session_state["pv_page"] = "overview"

    # Compact sidebar with branding, 6 pages, and automatic device indicator
    with st.sidebar:
        st.markdown(
            f"""
            <div class="pv-brand">
                <div class="pv-logo">PV</div>
                <div>
                    <div class="pv-brand-title">{APP_NAME}</div>
                    <div class="pv-brand-sub">{COURSE} · {TEAM}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown('<div class="pv-nav-caption">Navigation</div>', unsafe_allow_html=True)

        current_page = st.session_state["pv_page"]
        for page_key, label, icon in NAV_PAGES:
            is_active = current_page == page_key
            if st.button(
                label,
                icon=icon,
                key=f"nav_{page_key}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                st.session_state["pv_page"] = page_key
                st.rerun()

        device_info = get_device_info()
        st.markdown(
            f"""
            <div class="pv-sidebar-foot">
                <div><strong>Compute:</strong> {device_info['label']}</div>
                <div><strong>Dataset:</strong> Oxford-IIIT Pet</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    active = st.session_state["pv_page"]
    device_str = device_info["device"]

    if active == "overview":
        overview.render()
    elif active == "classical":
        classical.render(device_str)
    elif active == "classification":
        classification.render(device_str)
    elif active == "semantic":
        semantic.render(device_str)
    elif active == "instance":
        instance.render(device_str)
    elif active == "comparison":
        comparison.render()
    else:
        overview.render()


if __name__ == "__main__":
    main()
