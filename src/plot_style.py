"""Plot style: the author's study-style package when installed, else matplotlib defaults with a few readable settings.

study-style only changes the look (fonts, sizes, frame); results and figure contents are the same without it.
"""
from __future__ import annotations

try:
    from study_style import apply_study_style, configure_axis_style
except ImportError:  # not required to reproduce the results
    import matplotlib as mpl

    def apply_study_style(**_: object) -> None:
        mpl.rcdefaults()
        mpl.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.spines.top": False,
                             "axes.spines.right": False, "pdf.fonttype": 42})

    def configure_axis_style(ax, *, label_size=None, tick_size=None, **_: object):
        if label_size is not None:
            ax.xaxis.label.set_size(label_size)
            ax.yaxis.label.set_size(label_size)
        if tick_size is not None:
            ax.tick_params(axis="both", labelsize=tick_size)
        return ax

__all__ = ["apply_study_style", "configure_axis_style"]
