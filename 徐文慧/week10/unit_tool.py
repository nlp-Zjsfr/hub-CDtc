"""
单位换算工具（自选能力）：长度 / 质量 / 温度，本地计算，不联网。

搜到「英里、华氏度、磅」等外文资料时，用本工具换成常用公制单位，
避免模型心算换算出错。
"""

from __future__ import annotations

import time
from typing import Any

# 同类单位统一换算到基准，再转到目标
_LENGTH_TO_M = {
    "m": 1.0, "meter": 1.0, "meters": 1.0, "米": 1.0,
    "km": 1000.0, "kilometer": 1000.0, "kilometers": 1000.0, "千米": 1000.0, "公里": 1000.0,
    "cm": 0.01, "centimeter": 0.01, "centimeters": 0.01, "厘米": 0.01,
    "mm": 0.001, "millimeter": 0.001, "millimeters": 0.001, "毫米": 0.001,
    "mi": 1609.344, "mile": 1609.344, "miles": 1609.344, "英里": 1609.344,
    "ft": 0.3048, "foot": 0.3048, "feet": 0.3048, "英尺": 0.3048,
    "in": 0.0254, "inch": 0.0254, "inches": 0.0254, "英寸": 0.0254,
}

_MASS_TO_KG = {
    "kg": 1.0, "kilogram": 1.0, "kilograms": 1.0, "千克": 1.0, "公斤": 1.0,
    "g": 0.001, "gram": 0.001, "grams": 0.001, "克": 0.001,
    "mg": 1e-6, "milligram": 1e-6, "milligrams": 1e-6, "毫克": 1e-6,
    "t": 1000.0, "ton": 1000.0, "tonne": 1000.0, "吨": 1000.0,
    "lb": 0.45359237, "pound": 0.45359237, "pounds": 0.45359237, "磅": 0.45359237,
    "oz": 0.028349523125, "ounce": 0.028349523125, "ounces": 0.028349523125, "盎司": 0.028349523125,
}

_TEMP = {"c", "celsius", "摄氏度", "℃", "f", "fahrenheit", "华氏度", "℉", "k", "kelvin", "开尔文"}

TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": "unit_convert",
        "description": (
            "单位换算：长度（m/km/mi/ft…）、质量（kg/g/lb…）、温度（C/F/K）。"
            "搜到外文资料里的英里、华氏度、磅等时用本工具换成公制。"
            "\n不要用于：联网查资料 → 用 web_search；读网页正文 → 用 fetch_url。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "value": {
                    "type": "number",
                    "description": "要换算的数值，例如 100",
                },
                "from_unit": {
                    "type": "string",
                    "description": "原单位，如 mi / km / F / C / lb / kg",
                },
                "to_unit": {
                    "type": "string",
                    "description": "目标单位，如 km / C / kg",
                },
            },
            "required": ["value", "from_unit", "to_unit"],
        },
    },
}


def _norm_unit(unit: str) -> str:
    u = (unit or "").strip().lower()
    u = u.replace("°", "").replace("度", "")
    aliases = {
        "摄氏": "c", "华氏": "f", "开氏": "k",
        "celsius": "c", "fahrenheit": "f", "kelvin": "k",
        "℃": "c", "℉": "f",
    }
    return aliases.get(u, u)


def _category(unit: str) -> str | None:
    if unit in _LENGTH_TO_M:
        return "length"
    if unit in _MASS_TO_KG:
        return "mass"
    if unit in _TEMP or unit in {"c", "f", "k"}:
        return "temp"
    return None


def _convert_temp(value: float, frm: str, to: str) -> float:
    # 先转到开尔文
    if frm == "c":
        k = value + 273.15
    elif frm == "f":
        k = (value - 32.0) * 5.0 / 9.0 + 273.15
    elif frm == "k":
        k = value
    else:
        raise ValueError(f"未知温度单位 {frm}")

    if to == "c":
        return k - 273.15
    if to == "f":
        return (k - 273.15) * 9.0 / 5.0 + 32.0
    if to == "k":
        return k
    raise ValueError(f"未知温度单位 {to}")


def _format(value: float) -> str:
    if abs(value) >= 1e6 or (0 < abs(value) < 1e-4):
        return f"{value:.6g}"
    text = f"{value:.8f}".rstrip("0").rstrip(".")
    return text or "0"


def unit_convert(value: float, from_unit: str, to_unit: str) -> dict[str, Any]:
    started = time.perf_counter()

    def pack(ok: bool, content: str, error_type: str | None, **extra) -> dict[str, Any]:
        out = {
            "ok": ok,
            "content": content,
            "error_type": error_type,
            "latency_ms": int((time.perf_counter() - started) * 1000),
        }
        out.update(extra)
        return out

    try:
        num = float(value)
    except (TypeError, ValueError):
        return pack(
            False,
            f"【单位换算】参数错误：value=`{value}` 不是数字。不要编造结果。",
            "exec_error",
        )

    frm = _norm_unit(from_unit)
    to = _norm_unit(to_unit)
    cat_from = _category(frm)
    cat_to = _category(to)

    if cat_from is None or cat_to is None:
        return pack(
            False,
            f"【单位换算】不支持的单位：`{from_unit}` → `{to_unit}`。"
            "支持长度（m/km/mi/ft/in）、质量（kg/g/lb/oz）、温度（C/F/K）。不要编造。",
            "exec_error",
        )
    if cat_from != cat_to:
        return pack(
            False,
            f"【单位换算】不能跨类换算：`{from_unit}`（{cat_from}）→ `{to_unit}`（{cat_to}）。"
            "不要编造。",
            "exec_error",
        )

    try:
        if cat_from == "temp":
            result = _convert_temp(num, frm, to)
        elif cat_from == "length":
            result = num * _LENGTH_TO_M[frm] / _LENGTH_TO_M[to]
        else:
            result = num * _MASS_TO_KG[frm] / _MASS_TO_KG[to]
    except Exception as e:
        return pack(
            False,
            f"【单位换算】失败：{e}。不要编造。",
            "exec_error",
        )

    shown = _format(result)
    content = (
        f"【单位换算】{num} {from_unit} = {shown} {to_unit}。"
        "请直接使用该结果作答，不要自行重算。"
    )
    return pack(True, content, None, value=result, from_unit=frm, to_unit=to)
