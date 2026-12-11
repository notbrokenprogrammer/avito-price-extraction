import re

from prices import MASK, amount, candidates

TOKEN = re.compile(r"[а-яёa-z]+|\d+|[^\w\s]", re.I)

LEFT_CUES = {
    "предложение": r"(?:за|дам|даю|давай(?:те)?|предлагаю|предложить|возьму|заберу|готов отдать|по)\s*$",
    "бюджет": r"(?:бюджет|рас+читыва|располагаю|на руках|у меня есть|в пределах|больше нет|максимум|потолок).{0,30}$",
    "чужая цена": r"(?:в объявлении|предложили|раньше брал|покупал|скидк|доплат|доставк).{0,22}$",
    "характеристика": r"(?:размер|площадь|пробег|высот|ширин|возраст|метраж|метров|модель).{0,12}$",
}
RIGHT_CUES = {
    "покупка": r"^\W*(?:(?:я|можно|если|сегодня)\s+)?(?:заб[еи]р|забрал|возьм|отда|отдад|уступ|продад|куп|договор|готов|рассмотр|дам|даю|предлаг|интерес|устро)",
    "лимит": r"^\W*(?:на руках|максимум|потолок|бюджет|больше нет|налич|могу предложить)",
    "сравнение цен": r"^\W*(?:наш[её]л|видел|покупал|предлагали|доставк)",
    "дорого": r"^\W*(?:(?:для меня|мне|это) )?(?:дорого|много|не потяну)",
    "единица измерения": r"^\W*(?:кг|км|см|мм|лет|м²|кв|метр\w*|час\w*|недел\w*|минут\w*|год[ау]?|размер|месяц\w*|гб|штук\w*)\b",
}

BUDGET = re.compile(
    r"(?:бюджет|на руках|располагаю|потолок|максимум|цену вижу|рассчитыва[юл]|"
    r"могу (?:дать|предложить)|готов[аы]? (?:отдать|заплатить|платить)|"
    r"договорились|хотелось бы уложиться|предлагаю)[\s:=]*"
    r"(?:(?:на услугу|на|был|составляет|до|в|около|примерно|всего|максимум)\s*){0,3}[:=+~\-]?\s*$", re.I)
OFFER = re.compile(r"^[\s,.!?-]*(?:(?:я|сегодня|сам|же|это|мой)\s+)?(?:заберу|возьму|возьм[её]те|продадите|отдадите|потолок|бюджет|на руках|больше нет)\b", re.I)
UNIT = re.compile(r"^\W*(?:страниц\w*|листов|метр\w*|кг|км|мм|см|штук\w*|час(?:а|ов)?|минут\w*|квадрат\w*|соток|года?|лет|кв\b|л\.?\s*с|гб|раза?|января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)\b", re.I)
MEASURE = re.compile(r"(?:метров|размер|пробег|рост|ширина|высота|глубина|артикул|тн\s*вэд|страниц)\s*[:=]?\s*$", re.I)


def tokens(text):
    clean = MASK.sub(" ", text.lower().replace("ё", "е"))
    return ["#" if word.isdecimal() else word for word in TOKEN.findall(clean)]


def add_words(features, name, words):
    for word in words:
        features[f"{name}:{word}"] = 1
        features[f"{name}:основа={word[:4]}"] = 1
    for first, second in zip(words, words[1:]):
        features[f"{name}:{first[:5]} {second[:5]}"] = 1


def make_features(messages, vertical, mention, total, in_message):
    index, start, end = mention
    text = messages[index]["text"]
    price = text[start:end].lower()
    before = tokens(text[:start])
    after = tokens(text[end:])
    form = re.sub(r"\d", "9", price)
    digits = re.sub(r"\D", "", price)
    features = {
        "раздел": vertical,
        "форма": form,
        "единицы": re.sub(r"[\d.,\s]+", "", price),
        "количество цифр": str(len(digits)),
        "нулей в конце": str(len(digits) - len(digits.rstrip("0"))),
        "одно число в реплике": in_message == 1,
        "единственный кандидат": total == 1,
        "само число": price,
        "длина диалога": str(min(len(messages), 10)),
        "позиция": str(min(index, 6)),
        "последнее сообщение": index == len(messages) - 1,
        "цена занимает всю реплику": not text[:start].strip(" .,!?") and not text[end:].strip(" .,!?"),
        "первое сообщение": index == 0,
        "вопрос после цены": text[end:].lstrip().startswith("?"),
        "буква сразу справа": text[end:end + 1].isalpha(),
    }
    for rules, fragment in ((LEFT_CUES, text[:start].lower()), (RIGHT_CUES, text[end:].lower())):
        for name, pattern in rules.items():
            features[name] = bool(re.search(pattern, fragment))
    features["кандидатов в реплике"] = str(min(in_message, 6))
    features["кандидатов в диалоге"] = str(min(total, 8))
    features["есть денежная единица"] = bool(re.search(r"[₽$€]|тыс|руб|млн|[ркт]$", price))
    features["есть вопрос"] = "?" in text
    add_words(features, "реплика", before + ["цена"] + after)
    left, right = text[:start].lower().rstrip(), text[end:].lower().lstrip()
    features["явный бюджет"] = bool(
        re.search(r"(?:бюджет|располагаю|рассчитывал[аи]?|на руках|могу предложить|пределах)"
                  r"(?:\s+(?:на услугу|на|до|около|всего|максимум|примерно|есть|сумма)){0,3}\s*[:—-]?\s*$", left)
        or re.match(r"^(?:это )?(?:бюджет|мой предел|на руках|потолок|уложиться)\b", right)
    )
    features["явный размер"] = bool(re.search(r"(?:метров|размер|пробег|рост|ширина|высота)\s*$", left))
    previous = messages[index - 1]["text"].lower() if index else ""
    following = messages[index + 1]["text"].lower() if index + 1 < len(messages) else ""
    features["спросили бюджет"] = bool(re.search(r"бюджет|какую сумм|какую цен|сколько готовы|сколько хотите|ваша цена", previous))
    features["ответ на торг"] = bool(re.search(r"дешево|мало|торг|не отдам|не продам|дорого|не интересно", following))
    features["столько денег"] = bool(re.search(r"уложить|могу заплатить|больше нет|есть на руках|мой предел", text.lower()))
    for side, words in (("слева", before[::-1]), ("справа", after)):
        features[f"длина {side}"] = str(min(len(words), 8))
        add_words(features, side, words[:12])
        for pos, word in enumerate(words[:4]):
            features[f"{side} {pos}"] = word
            features[f"{side} {pos} основа"] = word[:4]
    for length in (2, 4, 6):
        features[f"символы до {length}"] = text[:start].lower().rstrip()[-length:]
        features[f"символы после {length}"] = text[end:].lower().lstrip()[:length]
    other_words = [word for j, msg in enumerate(messages) if j != index and not msg["side"]
                   for word in tokens(msg["text"])]
    add_words(features, "диалог", other_words[:100])
    for offset, name in ((-1, "предыдущая"), (1, "следующая")):
        if 0 <= index + offset < len(messages):
            add_words(features, name, tokens(messages[index + offset]["text"])[:45])
    return features


def signal(text, start, end):
    left, right, price = text[max(0, start - 80):start], text[end:end + 65], text[start:end]
    currency = re.search(r"руб|₽|тыс|[кkр]$", price, re.I)
    if (UNIT.search(right) or MEASURE.search(left)) and not currency:
        return -1
    offered_price = currency or not left.strip() or re.search(r"\b(?:за|по)\s*$", left, re.I)
    if BUDGET.search(left) or (offered_price and OFFER.search(right)):
        return 1
    if re.match(r"^\s+(?:наш[её]л|видел|покупал)\b", right, re.I):
        return -1
    return 0


def price_history(messages):
    mentions = [(i, a, b, amount(message["text"][a:b]))
                for i, message in enumerate(messages) for a, b in candidates(message["text"])]
    buyer = [value for i, a, b, value in mentions if not messages[i]["side"]]
    seller = [(i, value) for i, a, b, value in mentions if messages[i]["side"] and value > 0]
    history = {}
    for i, a, b, value in mentions:
        if messages[i]["side"]:
            continue
        earlier = [price for j, price in seller if j < i]
        history[i, a, b] = {
            "цена уже у продавца": value in earlier,
            "продавец повторил": any(j > i and price == value for j, price in seller),
            "меньше цены продавца": bool(earlier and value < earlier[-1]),
            "больше цены продавца": bool(earlier and value > earlier[-1]),
            "повтор покупателя": buyer.count(value) > 1,
        }
    return history
