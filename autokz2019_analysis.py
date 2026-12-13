# %% [markdown]
# # Рынок новых автомобилей Казахстана, январь–сентябрь 2019: очистка данных и анализ позиции «Меркур Авто»
#
# **Задачи**
# 1. *Техническая* — привести сырую выгрузку продаж к виду, пригодному для анализа и загрузки в BI, и оформить очистку
#    как воспроизводимый скрипт (функция `clean_autokz`), который можно применить к похожим выгрузкам.
# 2. *Аналитическая* — провести разведочный анализ рынка (EDA) и оценить положение автоцентра «Меркур Авто»
#    (Mercur Auto) на рынке: долю, средний чек, структуру продаж, сильные и слабые стороны.
#
# Ноутбук самодостаточен: достаточно положить рядом файл `autokz2019.csv` (или будет скачан по ссылке из задания).

# %%
import os
import re

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")

RAW_PATH = "autokz2019.csv"
RAW_URL = ("https://code.s3.yandex.net/high-education_higher-data-analytics/"
           "autokz2019.csv?etag=8366c71d33cc137ee3547c8c320a3940")
CLEAN_PATH = "autokz2019_clean.csv"
FIG_DIR = "figures"
RU_MON = ["янв", "фев", "мар", "апр", "май", "июн", "июл", "авг", "сен", "окт", "ноя", "дек"]


def mon(idx):
    """Подписи месяцев по-русски для оси X."""
    return [RU_MON[d.month - 1] for d in idx]
os.makedirs(FIG_DIR, exist_ok=True)

# Единый стиль графиков: синий — рынок, оранжевый — «Меркур Авто»
C_MARKET, C_MERCUR, C_GREY = "#257de0", "#f47230", "#9c9c9c"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "figure.figsize": (9, 4.5),
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 12, "font.size": 10,
})


def save(fig, name):
    """Сохраняет график в папку figures (для отчёта) и показывает его."""
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, name), bbox_inches="tight")
    plt.show()


# %% [markdown]
# ## 1. Загрузка и первичный осмотр
# Файл — CSV с разделителем `;` и десятичной **запятой**, поэтому задаём `sep=';'` и `decimal=','`:
# иначе цены вида `32246,99` прочитаются как строки.

# %%
source = RAW_PATH if os.path.exists(RAW_PATH) else RAW_URL
raw = pd.read_csv(source, sep=";", decimal=",", low_memory=False)
print("Размер:", raw.shape)
raw.info()

# %%
# Доля пропусков по столбцам, %
(raw.isna().mean() * 100).round(1).sort_values(ascending=False).to_frame("missing_%")

# %% [markdown]
# Наблюдения: `Форма расчета` пуста на 65 %, `Тип клиента`, `Сегмент`, `Модификация` — на 9–18 %.
# В `Год выпуска` встречаются значения `2 019`, в `Объём двиг, л,` — смесь запятых, точек, литер и мусора (`AT`, `#Н/Д`).

# %% [markdown]
# ## 2. Очистка
# Все шаги собраны в функции, чтобы тот же конвейер можно было запустить на новой выгрузке.
# Каждая функция отвечает за один столбец и содержит словарь/правило приведения.

# %%
# --- 2.1. Справочники -------------------------------------------------------

# Столбцы без аналитической ценности или с критичным числом пропусков (по заданию)
DROP_COLS = [
    "Наименование дилерского центра",  # Дилер
    "Форма расчета",                   # Тип платежа (65 % пропусков)
    "Сегмент",                         # дублирует Сегментацию 2013
    "Сегментация Eng",                 # Сегмент ЕПР — буквенный код того же Класса 2013
    "Локализация производства",        # Локализация
    "Тип клиента",
    "Модификация",
]

RENAME = {
    "Год": "year", "Месяц": "month", "Компания": "company", "Бренд": "brand", "Модель": "model",
    "Год выпуска": "release_year", "Страна-производитель": "country", "Вид топлива": "fuel_type",
    "Объём двиг, л,": "engine_volume", "Коробка передач": "transmission", "Тип привода": "drive_type",
    "Регион": "region", "Количество": "quantity", "Цена, USD": "price_usd", "Продажа, USD": "sale_usd",
    "Область": "province", "Сегментация 2013": "segment_2013", "Класс 2013": "class_2013",
}

MONTHS = {"Январь": 1, "Февраль": 2, "Март": 3, "Апрель": 4, "Май": 5, "Июнь": 6,
          "Июль": 7, "Август": 8, "Сентябрь": 9, "Октябрь": 10, "Ноябрь": 11, "Декабрь": 12}

# ISO 3166-1 alpha-3
COUNTRY_ISO3 = {
    "Республика Казахстан": "KAZ", "Российская Федерация": "RUS", "Япония": "JPN", "Турция": "TUR",
    "Таиланд": "THA", "США": "USA", "Германия": "DEU", "UK": "GBR", "Китай": "CHN", "Узбекистан": "UZB",
    "Австрия": "AUT", "Швеция": "SWE", "Корея": "KOR", "Нидерланды": "NLD", "Испания": "ESP",
    "Польша": "POL", "Бельгия": "BEL", "Венгрия": "HUN", "Белоруссия": "BLR",
}

# F — бензин, D — дизель, E — электро, HYB — гибрид. Числа ('2', '1,6', '0') — мусор/сдвиг столбцов.
FUEL = {"бензин": "F", "дизель": "D", "электричество": "E", "электро": "E", "гибрид": "HYB"}

# Неявные дубликаты названий компаний -> единое написание
COMPANY = {
    "Mercur Autos": "Mercur Auto", "Меркур Авто": "Mercur Auto",
    "Равон Моторс Казахстан": "Ravon Motors Kazakhstan", "Ravon Motors Kazakstan": "Ravon Motors Kazakhstan",
    "ММС Рус": "MMC Rus", "MMC RUS": "MMC Rus",
    "Автокапитал": "Autokapital",
    "Каспиан Моторс": "Caspian Motors",
    "Хино Моторс Казахстан": "Hino Motors Kazakhstan", "Hino Motors": "Hino Motors Kazakhstan",
    'ТОО "Eurasia Motor Zhaik"': "Eurasia Motor Zhaik",
}

# Тип привода: все варианты -> 4WD / FWD / RWD / 2WD
DRIVE = {
    "4wd": "4WD", "awd": "4WD", "полный": "4WD", "quattro": "4WD", "4motion": "4WD", "4x4": "4WD",
    "ff": "FWD", "fwd": "FWD", "передний": "FWD", "передний (ff)": "FWD",
    "rwd": "RWD", "задний": "RWD",
    # «2WD» и колёсная формула 4x2 — одна ведущая ось, но какая — не указано
    "2wd": "2WD", "4x2": "2WD", "4x2.2": "2WD",
}

JUNK = {"0", "#н/д", "", "nan"}  # значения-заглушки, которые считаем пропуском


# --- 2.2. Функции приведения столбцов --------------------------------------

def fix_shifted_rows(df):
    """В части строк Renault значения сдвинуты на столбец влево:
    в «Объёме» лежит КПП (AT/MT), в «Топливе» — объём (2, 1,6), в «КПП» — привод.
    Возвращаем значения на свои места; топливо восстановится позже по модели."""
    mask = df["engine_volume"].isin(["AT", "MT"]) & df["fuel_type"].str.fullmatch(r"[\d,\.]+", na=False)
    df.loc[mask, "transmission"] = df.loc[mask, "engine_volume"]
    df.loc[mask, "engine_volume"] = df.loc[mask, "fuel_type"]
    df.loc[mask, "fuel_type"] = np.nan
    return df, int(mask.sum())


def norm_fuel(s):
    v = str(s).strip().lower()
    return FUEL.get(v, np.nan)


def norm_drive(s):
    v = str(s).strip().lower().replace(" ", "").replace("х", "x")  # кириллическая «х» -> латинская
    v = {"передний(ff)": "передний (ff)"}.get(v, v)
    return DRIVE.get(v, np.nan)  # 'Астана', '0', '#Н/Д' -> пропуск


def norm_transmission(s):
    """Две категории: Автомат (AT, CVT, AMT, DSG, DCT, PDK, Tiptronic, редуктор электромобиля…)
    и Механика (MT, M/T, Мех., МКПП…)."""
    v = str(s).strip().upper()
    if v.lower() in JUNK or v in {"4WD", "TDI", "ПЕРЕДНИЙ"}:  # в столбец попал привод/двигатель
        return np.nan
    if "AMT" in v:  # «робот» — автоматизированная КПП
        return "Автомат"
    if re.search(r"[MМ]", v):  # латинская или кириллическая М: MT, МКП, Мех., 5M, M/T
        return "Механика"
    return "Автомат"


def parse_engine(s):
    """'1,6 MPI' -> 1.6; '4,98 L,' -> 4.98; '2.0h' -> 2.0. Мощность ('400 Л.С.'), кВт·ч и мусор -> NaN."""
    v = str(s).strip().upper().replace(",", ".")
    if v.lower() in JUNK or "Л.С" in v or "KWH" in v or v in {"AT", "MT"}:
        return np.nan
    v = re.sub(r"\s*L\.?$|L$", "", v)  # литера L
    m = re.search(r"\d+(?:\.\d+)?", v)
    return float(m.group()) if m else np.nan


def model_mode(df, col):
    """Мода столбца внутри пары бренд+модель — для восстановления пропусков и ошибок."""
    return df.groupby(["brand", "model"])[col].transform(
        lambda x: x.mode().iloc[0] if x.notna().any() else np.nan)


# %% [markdown]
# ### Конвейер очистки
# Порядок важен: сначала удаляем лишнее и явные дубликаты, затем чиним сдвинутые строки,
# затем нормализуем каждый столбец, после этого восстанавливаем пропуски по модели автомобиля.

# %%
def clean_autokz(raw, verbose=True):
    log = {}
    df = raw.copy()

    # 1) лишние столбцы, английские названия
    df = df.drop(columns=DROP_COLS).rename(columns=RENAME)

    # 2) полностью пустые строки и явные дубликаты
    n0 = len(df)
    df = df.dropna(how="all").reset_index(drop=True)
    log["пустых строк"] = n0 - len(df)
    # Явные дубликаты здесь только считаем: в выгрузке нет ID сделки, и одинаковые строки —
    # это в основном повторные продажи одинаковых машин (одна модель, цена, месяц, дилер).
    # Их удаление вдвое занижает рынок, поэтому в шаге 12 они схлопываются с суммированием.
    log["явных дубликатов (найдено)"] = int(df.duplicated().sum())

    # 3) сдвинутые строки
    df, log["строк со сдвигом столбцов"] = fix_shifted_rows(df)

    # 4) строковые категории
    df["company"] = df["company"].str.strip().replace(COMPANY)
    df["country"] = df["country"].str.strip().map(COUNTRY_ISO3)
    df["fuel_type"] = df["fuel_type"].map(norm_fuel)
    df["drive_type"] = df["drive_type"].map(norm_drive)
    df["transmission"] = df["transmission"].map(norm_transmission)
    df["region"] = df["region"].str.strip().str.title()
    df["province"] = (df["province"].str.strip()
                      .str.replace(r"^г\.\s*", "г. ", regex=True)
                      .str.replace("Экспорт область", "Экспорт")
                      .str.title())

    # 5) год выпуска: '2 019' -> 2019
    df["release_year"] = pd.to_numeric(df["release_year"].astype("string").str.replace(" ", ""),
                                       errors="coerce").astype("Int64")

    # 6) объём двигателя
    df["engine_volume"] = df["engine_volume"].map(parse_engine)
    niva = (df["brand"] == "Chevrolet") & (df["model"] == "Niva")
    log["исправлено объёмов Chevrolet Niva"] = int((niva & (df["engine_volume"] != 1.7)).sum())
    df.loc[niva, "engine_volume"] = 1.7  # «21.7», «8.7»… — к 1.7 приписаны лишние цифры
    df["engine_volume"] = df["engine_volume"].round(1)  # 1.596 -> 1.6, 2.693 -> 2.7

    # 7) восстановление пропусков по модели (мода внутри бренд+модель)
    for col in ["fuel_type", "transmission", "drive_type", "engine_volume"]:
        before = df[col].isna().sum()
        df[col] = df[col].fillna(model_mode(df, col))
        log[f"заполнено пропусков: {col}"] = int(before - df[col].isna().sum())

    # 8) у легковых машин объём > 7 л — ошибка ввода (у VW Polo «8.7»); заменяем модой модели.
    #    У грузовиков/автобусов 7–13 л — норма, их не трогаем.
    bad = (df["segment_2013"] != "Коммерческие автомобили") & (df["engine_volume"] > 7)
    df.loc[bad, "engine_volume"] = np.nan
    df["engine_volume"] = df["engine_volume"].fillna(model_mode(df, "engine_volume"))
    log["исправлено завышенных объёмов легковых"] = int(bad.sum())

    # 9) электромобили: объёма нет. У Jaguar I-Pace стояло «400 л.с.» — мощность вместо объёма
    df.loc[df["fuel_type"] == "E", "engine_volume"] = 0.0

    # 10) числовые столбцы и аномалии
    no_qty = df["quantity"].isna()  # 6 строк: количество пусто, сумма продажи 0 — продажи не было
    log["строк без количества (удалено)"] = int(no_qty.sum())
    df = df[~no_qty].copy()
    df["quantity"] = df["quantity"].astype(int)
    df["price_usd"] = df["price_usd"].astype(float).round(2)
    df["sale_usd"] = df["sale_usd"].astype(float).round(2)
    # возврат (quantity < 0) и оптовые сделки (>= 10 шт. в исходной строке) оставляем, но помечаем флагами
    df["is_return"] = df["quantity"] < 0
    df["is_wholesale"] = df["quantity"] >= 10
    df["is_export"] = df["region"] == "Экспорт"

    # 11) дата продажи = последний день месяца
    df["sale_date"] = (pd.to_datetime(dict(year=df["year"], month=df["month"].map(MONTHS), day=1))
                       + pd.offsets.MonthEnd(0))
    df = df.drop(columns=["year", "month"])

    # 12) дубликаты: одинаковые строки (с учётом нормализации) объединяем в одну,
    #     суммируя количество и выручку. Дублей не остаётся, а объём продаж сохраняется.
    #     Флаги возврата/опта посчитаны до объединения и входят в ключ, поэтому не смешиваются.
    n0, units0, usd0 = len(df), df["quantity"].sum(), df["sale_usd"].sum()
    keys = [c for c in df.columns if c not in ("quantity", "sale_usd")]
    df = (df.groupby(keys, dropna=False, observed=True, sort=False)
            .agg(quantity=("quantity", "sum"), sale_usd=("sale_usd", "sum"))
            .reset_index())
    assert df["quantity"].sum() == units0 and abs(df["sale_usd"].sum() - usd0) < 1
    log["строк объединено (дубликаты схлопнуты)"] = n0 - len(df)

    # 13) финальные типы
    for col in ["fuel_type", "transmission", "drive_type", "segment_2013", "class_2013"]:
        df[col] = df[col].astype("category")

    cols = ["sale_date", "company", "brand", "model", "release_year", "country", "fuel_type",
            "engine_volume", "transmission", "drive_type", "segment_2013", "class_2013",
            "region", "province", "quantity", "price_usd", "sale_usd",
            "is_return", "is_wholesale", "is_export"]
    df = df[cols]
    if verbose:
        for k, v in log.items():
            print(f"{k:45s} {v:>7,}")
    return df, log


df, clean_log = clean_autokz(raw)
print("\nИтоговый размер:", df.shape)

# %% [markdown]
# ### Проверка результата очистки

# %%
df.info()

# %%
for col in ["company", "country", "fuel_type", "transmission", "drive_type", "region", "province"]:
    print(f"--- {col}: {df[col].nunique()} знач.")
    print(df[col].value_counts(dropna=False).head(40).to_dict())

# %%
print("Объём двигателя:", sorted(df["engine_volume"].dropna().unique()))
print("Год выпуска:", df["release_year"].value_counts(dropna=False).sort_index().to_dict())
print("Даты продаж:", sorted(df["sale_date"].dt.date.unique()))
print("Пропуски:\n", df.isna().sum()[df.isna().sum() > 0])
print("Явных дубликатов:", df.duplicated().sum())
assert (df["sale_usd"] - df["quantity"] * df["price_usd"]).abs().max() < 1, "сумма != цена * кол-во"

# %%
# Аномалии в количестве
print("Возвраты:")
display(df[df["is_return"]][["sale_date", "company", "brand", "model", "quantity", "sale_usd"]])
print("Крупнейшие оптовые сделки:")
display(df.nlargest(8, "quantity")[["sale_date", "company", "brand", "model", "region", "quantity", "price_usd", "sale_usd"]])

# %% [markdown]
# **Как обрабатываются аномалии:**
# * `quantity = -1` (Skoda Superb) — возврат: строку не удаляем, она корректно уменьшает выручку; помечена `is_return`.
# * Строки с 50–115 машинами (Skoda Octavia ×100 в Таразе, Lada 4x4 ×115, VW Polo ×79, автобусы Daewoo ×50) —
#   оптовые поставки таксопаркам и автопаркам. Это реальные продажи, их оставляем, но помечаем `is_wholesale`,
#   а средний чек считаем на единицу (`sale_usd / quantity`), чтобы опт не искажал сравнение.
# * Регион «Экспорт» — машины, вывезенные за пределы Казахстана; для внутреннего рынка их исключаем (`is_export`).

# %% [markdown]
# ### Почему дубликаты схлопываются, а не удаляются
# В выгрузке нет идентификатора сделки, поэтому две продажи одинаковой Toyota Camry одному типу клиента
# в одном месяце неотличимы. Проверим оба варианта по внешнему ориентиру: по данным АКАБ за январь–сентябрь
# 2019 г. официальные дилеры продали **51 871** новый автомобиль.

# %%
dedup_raw = raw.drop(columns=DROP_COLS).drop_duplicates()
mk = df[~df.is_export]
print(f"Если удалить дубликаты:     {dedup_raw.loc[dedup_raw['Регион'] != 'ЭКСПОРТ', 'Количество'].sum():>8,.0f} автомобилей")
print(f"Если схлопнуть дубликаты:   {mk['quantity'].sum():>8,} автомобилей (ориентир АКАБ: 51 871)")
top_del = dedup_raw.groupby("Бренд")["Количество"].sum()
top_agg = mk.groupby("brand")["quantity"].sum()
print("Доли Lada / Toyota / Hyundai при удалении, %:   ",
      (top_del[["Lada", "Toyota", "Hyundai"]] / top_del.sum() * 100).round(1).tolist())
print("Доли Lada / Toyota / Hyundai при схлопывании, %:",
      (top_agg[["Lada", "Toyota", "Hyundai"]] / top_agg.sum() * 100).round(1).tolist())

# %% [markdown]
# Удаление дубликатов теряет ~42 % продаж и непропорционально «режет» бренды, у которых каждая машина —
# отдельная строка (Toyota, Hyundai): Toyota падает с 20 % до ~8 % рынка.
# Схлопывание даёт объём, совпадающий с данными АКАБ, и при этом в итоговом файле нет ни одной повторяющейся строки.

# %%
df.to_csv(CLEAN_PATH, index=False, encoding="utf-8")
print("Сохранено:", CLEAN_PATH, df.shape)

# %% [markdown]
# ## 3. Разведочный анализ рынка (EDA)
# Для анализа внутреннего рынка исключаем экспорт. Единица продаж — автомобиль (`quantity`), деньги — `sale_usd`.

# %%
mkt = df[~df["is_export"]].copy()
TOTAL_UNITS, TOTAL_USD = mkt["quantity"].sum(), mkt["sale_usd"].sum()
print(f"Внутренний рынок, янв–сен 2019: {TOTAL_UNITS:,} автомобилей на ${TOTAL_USD/1e6:,.1f} млн; "
      f"средняя цена за автомобиль ${TOTAL_USD/TOTAL_UNITS:,.0f}")
print(f"Экспорт: {df.loc[df.is_export, 'quantity'].sum():,} шт.")
mkt[["price_usd", "engine_volume", "quantity"]].describe(percentiles=[.05, .25, .5, .75, .95]).T

# %%
# Распределения: цена, объём двигателя, год выпуска (взвешено по количеству машин)
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
w = mkt["quantity"].clip(lower=0)
axes[0].hist(mkt["price_usd"] / 1000, bins=np.arange(0, 125, 5), weights=w, color=C_MARKET, rwidth=0.9)
axes[0].set(title="Цена автомобиля", xlabel="тыс. USD", ylabel="автомобилей")
axes[0].axvline(np.average(mkt["price_usd"], weights=w) / 1000, color="#191919", ls="--", lw=1)
ev = mkt[mkt["engine_volume"] > 0]
axes[1].hist(ev["engine_volume"], bins=np.arange(0.9, 7.1, 0.2), weights=ev["quantity"].clip(lower=0),
             color=C_MARKET, rwidth=0.9)
axes[1].set(title="Объём двигателя (легковые и SUV < 7 л)", xlabel="л")
ry = mkt.groupby("release_year")["quantity"].sum()
axes[2].bar(ry.index.astype(str), ry.values, color=C_MARKET, width=0.6)
axes[2].set(title="Год выпуска", ylabel="автомобилей")
for ax in axes:
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
save(fig, "01_distributions.png")
print("Доли по году выпуска, %:", (ry / ry.sum() * 100).round(1).to_dict())
print("Доля машин дороже $100k, %:", round(mkt.loc[mkt.price_usd > 100_000, "quantity"].sum() / TOTAL_UNITS * 100, 2))

# %% [markdown]
# Цена имеет сильную правостороннюю асимметрию: основная масса — $10–35 тыс., хвост до $330 тыс.
# (премиальные SUV, грузовики, автобусы). Самые частые объёмы — 1.6, 2.0, 2.5 и 2.7 л.
# Рынок продаёт в основном машины текущего (2019) и прошлого (2018) модельного года.

# %%
def top_share(frame, col, n=10, by="quantity"):
    t = frame.groupby(col, observed=True)[by].sum().sort_values(ascending=False)
    out = pd.DataFrame({by: t, "share_%": t / t.sum() * 100})
    return out.head(n)


brands = top_share(mkt, "brand", 12)
brands_usd = top_share(mkt, "brand", 12, by="sale_usd")
display(brands, brands_usd)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
b = brands.iloc[::-1]
axes[0].barh(b.index, b["quantity"], color=C_MARKET, height=0.65)
axes[0].set(title="Топ-12 брендов, автомобилей")
for y, (q, s) in enumerate(zip(b["quantity"], b["share_%"])):
    axes[0].text(q, y, f"  {s:.1f}%", va="center", fontsize=9)
bu = brands_usd.iloc[::-1]
axes[1].barh(bu.index, bu["sale_usd"] / 1e6, color=C_MARKET, height=0.65)
axes[1].set(title="Топ-12 брендов, выручка, млн USD")
for y, (q, s) in enumerate(zip(bu["sale_usd"] / 1e6, bu["share_%"])):
    axes[1].text(q, y, f"  {s:.1f}%", va="center", fontsize=9)
save(fig, "02_brands.png")

# %%
models = (mkt.groupby(["brand", "model"])["quantity"].sum().sort_values(ascending=False).head(10)
          .rename("quantity").to_frame())
models["share_%"] = models["quantity"] / TOTAL_UNITS * 100
models

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
reg = top_share(mkt, "region", 12).iloc[::-1]
axes[0].barh(reg.index, reg["quantity"], color=C_MARKET, height=0.65)
axes[0].set(title="Продажи по городам, автомобилей")
for y, (q, s) in enumerate(zip(reg["quantity"], reg["share_%"])):
    axes[0].text(q, y, f"  {s:.1f}%", va="center", fontsize=9)
monthly = mkt.groupby("sale_date")["quantity"].sum()
axes[1].plot(mon(monthly.index), monthly.values, color=C_MARKET, lw=2, marker="o", ms=6)
axes[1].set(title="Продажи по месяцам, автомобилей", ylim=(0, monthly.max() * 1.15))
save(fig, "03_regions_months.png")
print((monthly).to_dict())

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, col, title in zip(axes, ["fuel_type", "transmission", "segment_2013"],
                          ["Тип топлива", "Коробка передач", "Сегмент"]):
    t = top_share(mkt, col, 10).iloc[::-1]
    ax.barh(t.index.astype(str), t["share_%"], color=C_MARKET, height=0.6)
    ax.set(title=title, xlabel="% автомобилей")
    for y, s in enumerate(t["share_%"]):
        ax.text(s, y, f" {s:.1f}%", va="center", fontsize=9)
save(fig, "04_fuel_transmission_segment.png")
for col in ["fuel_type", "transmission", "drive_type", "segment_2013", "class_2013", "country"]:
    display(top_share(mkt, col, 8).round(1))

# %%
# Взаимосвязи: цена по сегментам и связь объёма двигателя с ценой
seg_price = mkt.groupby("segment_2013", observed=True).apply(
    lambda g: pd.Series({"units": g.quantity.sum(), "avg_price": g.sale_usd.sum() / g.quantity.sum(),
                         "median_price": g.price_usd.median()}))
display(seg_price.sort_values("avg_price"))
pc = mkt[(mkt.engine_volume > 0) & (mkt.segment_2013 != "Коммерческие автомобили")]
print("Корреляция Спирмена объём–цена (легковые/SUV):",
      round(pc["engine_volume"].corr(pc["price_usd"], method="spearman"), 2))
print("Доля оптовых строк в штуках, %:", round(mkt.loc[mkt.is_wholesale, "quantity"].sum() / TOTAL_UNITS * 100, 1))
print("Топ компаний (дистрибьюторов) по штукам:")
display(top_share(mkt, "company", 10))

# %% [markdown]
# ## 4. Позиция «Меркур Авто» на рынке
# Mercur Auto — официальный дистрибьютор **Volkswagen, Audi и Porsche** в Казахстане.
# Поэтому сравниваем компанию и со всем рынком, и с рынком её брендов, и с премиальным сегментом.

# %%
MERC = "Mercur Auto"
mm = mkt[mkt["company"] == MERC]
m_units, m_usd = mm["quantity"].sum(), mm["sale_usd"].sum()
rank = mkt.groupby("company")["sale_usd"].sum().rank(ascending=False)[MERC]
rank_u = mkt.groupby("company")["quantity"].sum().rank(ascending=False)[MERC]
kpi = pd.DataFrame({
    "Mercur Auto": [m_units, m_usd / 1e6, m_usd / m_units, mm.loc[mm.release_year == 2019, "quantity"].sum() / m_units * 100,
                    mm["region"].nunique(), mm["model"].nunique()],
    "Рынок": [TOTAL_UNITS, TOTAL_USD / 1e6, TOTAL_USD / TOTAL_UNITS,
              mkt.loc[mkt.release_year == 2019, "quantity"].sum() / TOTAL_UNITS * 100, mkt["region"].nunique(), mkt["model"].nunique()],
}, index=["Продано, шт.", "Выручка, млн USD", "Средний чек, USD", "Доля машин 2019 г.в., %",
          "Городов присутствия", "Моделей"])
print(f"Доля рынка: {m_units/TOTAL_UNITS*100:.2f}% в штуках, {m_usd/TOTAL_USD*100:.2f}% в деньгах; "
      f"место среди {mkt.company.nunique()} компаний: {rank:.0f} по выручке, {rank_u:.0f} по штукам")
kpi.round(1)

# %%
# Доля Mercur в продажах «своих» брендов: кто ещё продаёт VW/Audi/Porsche
own = mkt[mkt["brand"].isin(["Volkswagen", "Audi", "Porsche"])]
bshare = own.pivot_table(index="brand", columns="company", values="quantity", aggfunc="sum", fill_value=0)
bshare["Mercur share_%"] = bshare[MERC] / bshare.sum(axis=1) * 100
display(bshare)
# Mercur в рейтинге брендов: место VW среди всех брендов
print("Место Volkswagen среди брендов по штукам:",
      int(mkt.groupby("brand")["quantity"].sum().rank(ascending=False)["Volkswagen"]))

# %%
# Сравнение со свопоставимыми брендами и с премиальным сегментом
premium = ["Audi", "BMW", "Mercedes-Benz", "Lexus", "Porsche", "Land Rover", "Infiniti", "Jaguar",
           "Volvo", "Cadillac", "Mini"]
pr = mkt[mkt["brand"].isin(premium)]
pr_t = pr.groupby("brand")[["quantity", "sale_usd"]].sum().sort_values("quantity", ascending=False)
pr_t["avg_check"] = pr_t["sale_usd"] / pr_t["quantity"]
pr_t["share_%"] = pr_t["quantity"] / pr_t["quantity"].sum() * 100
display(pr_t.round(1))
mass = ["Volkswagen", "Skoda", "Kia", "Hyundai", "Toyota", "Renault", "Nissan", "Chevrolet", "Mazda"]
ms = mkt[mkt.brand.isin(mass)].groupby("brand")[["quantity", "sale_usd"]].sum()
ms["avg_check"] = ms.sale_usd / ms.quantity
display(ms.sort_values("quantity", ascending=False).round(0))

# %%
# Региональная доля Mercur
rg = mkt.groupby("region")["quantity"].sum().rename("market").to_frame()
rg["mercur"] = mm.groupby("region")["quantity"].sum()
rg = rg.dropna()
rg["share_%"] = rg["mercur"] / rg["market"] * 100
rg["mercur_structure_%"] = rg["mercur"] / m_units * 100
rg = rg.sort_values("mercur", ascending=False)
display(rg.round(2))

fig, ax = plt.subplots(figsize=(9, 3.8))
r = rg.iloc[::-1]
ax.barh(r.index, r["share_%"], color=C_MERCUR, height=0.6)
ax.axvline(m_units / TOTAL_UNITS * 100, color="#191919", ls="--", lw=1)
ax.text(m_units / TOTAL_UNITS * 100, -0.75, " средняя доля по стране", fontsize=9, va="center")
for y, (s, q) in enumerate(zip(r["share_%"], r["mercur"])):
    ax.text(s, y, f" {s:.2f}%  ({q:.0f} шт.)", va="center", fontsize=9)
ax.set(title="Доля «Меркур Авто» в продажах города, %", xlabel="% автомобилей",
       xlim=(0, r["share_%"].max() * 1.35))
save(fig, "05_mercur_regions.png")

# %%
# Структура продаж Mercur vs рынок (доли в штуках)
def structure(col):
    a = mkt.groupby(col, observed=True)["quantity"].sum()
    b = mm.groupby(col, observed=True)["quantity"].sum()
    out = pd.DataFrame({"Рынок, %": a / a.sum() * 100, "Mercur, %": b / b.sum() * 100}).fillna(0)
    out["Доля Mercur в категории, %"] = (b / a * 100).fillna(0)
    return out.sort_values("Рынок, %", ascending=False)


for col in ["segment_2013", "class_2013", "fuel_type", "transmission", "drive_type", "country"]:
    print(f"=== {col}")
    display(structure(col).round(2))

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, col, title in zip(axes, ["class_2013", "transmission"], ["Класс автомобиля", "Коробка передач"]):
    s = structure(col)
    s = s[(s["Рынок, %"] > 1.5) | (s["Mercur, %"] > 0)].iloc[::-1]
    y = np.arange(len(s))
    ax.barh(y + 0.2, s["Рынок, %"], height=0.38, color=C_MARKET, label="Рынок")
    ax.barh(y - 0.2, s["Mercur, %"], height=0.38, color=C_MERCUR, label="Mercur Auto")
    ax.set_yticks(y, s.index.astype(str))
    ax.set(title=f"Структура продаж: {title.lower()}", xlabel="% автомобилей")
    ax.legend(frameon=False, loc="lower right")
save(fig, "06_mercur_structure.png")

# %%
# Средний чек: Mercur vs рынок в целом и внутри сопоставимых классов
def avg_check(frame, col):
    g = frame.groupby(col, observed=True)[["sale_usd", "quantity"]].sum()
    return g["sale_usd"] / g["quantity"]


chk = pd.DataFrame({"Рынок": avg_check(mkt, "class_2013"), "Mercur": avg_check(mm, "class_2013")}).dropna()
chk["Mercur / рынок"] = chk["Mercur"] / chk["Рынок"]
display(chk.round(2))
mb = mm.groupby("brand")[["quantity", "sale_usd"]].sum()
mb["avg_check"] = mb.sale_usd / mb.quantity
mb["share_units_%"] = mb.quantity / mb.quantity.sum() * 100
mb["share_usd_%"] = mb.sale_usd / mb.sale_usd.sum() * 100
display(mb.round(1))
print("Топ моделей Mercur:")
display(mm.groupby(["brand", "model"])["quantity"].sum().sort_values(ascending=False).head(10))
print("Оптовые строки Mercur:", mm.is_wholesale.sum(), "| макс. штук в строке:", mm.quantity.max())

# %%
# Динамика по месяцам: индекс к январю, Mercur vs рынок (одна шкала)
dyn = pd.DataFrame({"Рынок": mkt.groupby("sale_date")["quantity"].sum(),
                    "Mercur Auto": mm.groupby("sale_date")["quantity"].sum()}).fillna(0)
dyn["Доля Mercur, %"] = dyn["Mercur Auto"] / dyn["Рынок"] * 100
display(dyn.round(2))
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(mon(dyn.index), dyn["Доля Mercur, %"], color=C_MERCUR, lw=2, marker="o", ms=6)
ax.axhline(m_units / TOTAL_UNITS * 100, color=C_GREY, ls="--", lw=1)
ax.set(title="Доля «Меркур Авто» в продажах рынка по месяцам, %", ylim=(0, dyn["Доля Mercur, %"].max() * 1.3))
for x, v in zip(mon(dyn.index), dyn["Доля Mercur, %"]):
    ax.annotate(f"{v:.2f}", (x, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9)
save(fig, "07_mercur_monthly.png")

# %%
# Кто продаёт Volkswagen по месяцам: с июня продажи VW отражаются за Volkswagen Group Rus
vwm = (mkt[mkt.brand == "Volkswagen"]
       .assign(seller=lambda d: np.where(d.company == MERC, "Mercur Auto",
                                         np.where(d.company == "Volkswagen Group Rus", "Volkswagen Group Rus",
                                                  "Партнёрские дилеры")))
       .pivot_table(index="sale_date", columns="seller", values="quantity", aggfunc="sum", fill_value=0))
display(vwm)
fig, ax = plt.subplots(figsize=(9, 3.8))
x = np.arange(len(vwm)); bottom = np.zeros(len(vwm))
for col, color in [("Mercur Auto", C_MERCUR), ("Volkswagen Group Rus", C_MARKET), ("Партнёрские дилеры", C_GREY)]:
    if col in vwm:
        ax.bar(x, vwm[col], bottom=bottom, color=color, width=0.6, label=col, edgecolor="white", linewidth=1)
        bottom += vwm[col].values
ax.set_xticks(x, mon(vwm.index))
ax.set(title="Продажи Volkswagen по продавцам, автомобилей", ylim=(0, bottom.max() * 1.25))
ax.legend(frameon=False, ncols=3, loc="upper left")
save(fig, "08_vw_sellers.png")

# %%
# Mercur без Volkswagen: динамика Audi + Porsche
display(mm.pivot_table(index="sale_date", columns="brand", values="quantity", aggfunc="sum", fill_value=0))
print("Год выпуска машин Mercur, шт.:", mm.groupby("release_year")["quantity"].sum().to_dict())

# %% [markdown]
# ## 5. Выводы
# Итоговые выводы с цифрами приведены в отчёте; ключевые числа выше получены этим ноутбуком.
