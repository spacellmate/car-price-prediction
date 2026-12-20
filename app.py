from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Оценка стоимости автомобиля", layout="wide")
st.title("Предсказание стоимости автомобиля")
st.caption("Учебная модель Ridge. Прогноз в денежных единицах исходного датасета, не в рублях.")

@st.cache_resource
def load_model():
    with open(ROOT / "model.pickle", "rb") as f:
        return pickle.load(f)

@st.cache_data
def load_data():
    return pd.read_csv(ROOT / "eda_data.csv")

try:
    saved = load_model()
except Exception as exc:
    st.error(f"Не удалось загрузить модель: {exc}")
    st.stop()

def predict(data):
    data = data.copy()
    nums = saved["numeric_columns"]
    cats = saved["categorical_columns"]
    missing = [c for c in nums + cats if c not in data]
    if missing:
        raise ValueError(f"Нет столбцов: {', '.join(missing)}")
    for c in nums + ["seats"]:
        original = data[c]
        data[c] = pd.to_numeric(original.astype("string").str.extract(r"([-+]?\d*\.?\d+)", expand=False), errors="coerce")
        if (original.notna() & data[c].isna()).any():
            raise ValueError(f"В столбце {c} есть нераспознаваемые числа")
        if np.isinf(data[c].dropna()).any():
            raise ValueError(f"В столбце {c} есть бесконечность")
    numeric = data[nums].fillna(saved["medians"])
    scaled = pd.DataFrame(saved["scaler"].transform(numeric), columns=nums, index=data.index)
    categorical = pd.DataFrame(index=data.index)
    for c in cats:
        values = data[c].fillna(saved["category_modes"][c]).astype(str)
        levels = saved["category_levels"][c]
        if c == "seats":
            lookup = {float(v): v for v in levels}
            values = data[c].fillna(float(saved["category_modes"][c])).map(lambda v: lookup.get(float(v), str(v)))
        unknown = sorted(set(values) - set(levels))
        if unknown:
            raise ValueError(f"Неизвестные значения в {c}: {unknown}. Допустимы: {levels}")
        categorical[c] = pd.Categorical(values, categories=levels)
    encoded = pd.get_dummies(categorical, drop_first=True, dtype=float)
    prepared = pd.concat([scaled, encoded], axis=1).reindex(columns=saved["feature_columns"], fill_value=0)
    return saved["model"].predict(prepared)

eda_tab, pred_tab, coef_tab = st.tabs(["Анализ данных", "Прогноз цены", "Коэффициенты"])
with eda_tab:
    st.header("Данные обучающей выборки")
    try:
        df = load_data()
        st.write(f"Объектов: {len(df):,}")
        fig, ax = plt.subplots()
        ax.hist(df["selling_price"].dropna(), bins=50)
        ax.set(xlabel="Цена", ylabel="Количество", title="Распределение цен: видны дорогие выбросы")
        st.pyplot(fig); plt.close(fig)
        fig, ax = plt.subplots()
        ax.scatter(df["max_power"], df["selling_price"], alpha=0.25, s=12)
        ax.set(xlabel="Мощность, bhp", ylabel="Цена", title="Мощность и цена")
        st.pyplot(fig); plt.close(fig)
        st.subheader("Медианная цена по типу коробки передач")
        st.bar_chart(df.groupby("transmission")["selling_price"].median())
        st.caption("Это наблюдаемые связи, а не доказательство причинного влияния.")
    except Exception as exc:
        st.error(f"Не удалось прочитать eda_data.csv: {exc}")

with pred_tab:
    mode = st.radio("Способ ввода", ["Одна машина", "CSV-файл"], horizontal=True)
    labels = {"year": "Год выпуска", "km_driven": "Пробег, км", "mileage": "Экономичность, км/л (км/кг для газового топлива)", "engine": "Объём двигателя, см³", "max_power": "Мощность, bhp", "fuel": "Топливо", "seller_type": "Тип продавца", "transmission": "Коробка передач", "owner": "История владения", "seats": "Количество мест"}
    if mode == "Одна машина":
        with st.form("car"):
            values = {}
            for c in saved["numeric_columns"]:
                default = float(saved["medians"][c])
                values[c] = st.number_input(labels.get(c, c), min_value=0.0, value=default)
            for c in saved["categorical_columns"]:
                levels = saved["category_levels"][c]
                values[c] = st.selectbox(labels.get(c, c), levels)
            submit = st.form_submit_button("Рассчитать цену")
        if submit:
            try:
                result = predict(pd.DataFrame([values]))[0]
                st.metric("Прогноз цены", f"{result:,.0f}")
                if result < 0:
                    st.warning("Линейная модель дала отрицательную цену. Для этого объекта прогноз ненадёжен; значение не обрезано искусственно.")
            except Exception as exc:
                st.error(str(exc))
    else:
        st.write("Обязательные столбцы:")
        st.code(",".join(saved["input_columns"]))
        example = {c: float(saved["medians"][c]) for c in saved["numeric_columns"]}
        example.update({c: saved["category_levels"][c][0] for c in saved["categorical_columns"]})
        st.download_button("Скачать пример CSV", pd.DataFrame([example]).to_csv(index=False).encode("utf-8-sig"), "example.csv", "text/csv")
        uploaded = st.file_uploader("CSV с заголовками, разделитель — запятая", type=["csv"])
        if uploaded is not None:
            try:
                incoming = pd.read_csv(uploaded)
                if incoming.empty:
                    raise ValueError("CSV не содержит строк")
                result = incoming.copy()
                result["predicted_price"] = predict(incoming)
                st.dataframe(result)
                if (result["predicted_price"] < 0).any():
                    st.warning("Есть отрицательные прогнозы: ограничение линейной модели.")
                st.download_button("Скачать прогнозы", result.to_csv(index=False).encode("utf-8-sig"), "predictions.csv", "text/csv")
            except Exception as exc:
                st.error(str(exc))
    st.info("Оценка приблизительная. Модель не учитывает марку, состояние и актуальную рыночную ситуацию. Числовые пропуски заменяются обучающими медианами; неизвестные категории отклоняются.")

with coef_tab:
    st.header("Коэффициенты Ridge")
    coefficients = pd.Series(np.asarray(saved["model"].coef_).ravel(), index=saved["feature_columns"], name="Коэффициент").sort_values()
    fig, ax = plt.subplots(figsize=(10, max(5, len(coefficients) * 0.3)))
    coefficients.plot.barh(ax=ax)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Изменение прогноза при увеличении признака на единицу")
    st.pyplot(fig); plt.close(fig)
    st.dataframe(coefficients.to_frame())
    st.caption("Числовые признаки стандартизованы: единица соответствует одному обучающему стандартному отклонению. Категории закодированы 0/1: коэффициент сравнивает категорию с базовой. Поэтому их модули нельзя напрямую считать единой шкалой важности.")
    st.write("Базовые категории:", {c: saved["category_levels"][c][0] for c in saved["categorical_columns"]})
