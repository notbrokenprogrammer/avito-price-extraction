import re

NUMBER = r"\d+(?:(?:[ \t\xa0\u202f'’]+\d{3}(?!\d))|(?:[.,]\d+))*"
SPACE = r"[ \t\xa0\u202f]*"
SCALE = r"(?:миллион(?:а|ов)?|млн|мил|мл|лям(?:а|ов)?|тысяч(?:а|и|у)?|тыщ[аиу]?|тыс|тыр|т\.?\s*р|кк|[ктмk])"
CURRENCY = r"(?:рублей|рубля|рубль|руб|р|[₽$€])"
UNIT = rf"{SCALE}(?![а-яёa-z])(?:\.?{SPACE}{CURRENCY})?|{CURRENCY}"
MONEY = re.compile(rf"{NUMBER}(?:{SPACE}(?:{UNIT})(?![а-яёa-z]))?", re.I)
ONES = "ноль один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать".split()
TENS = "двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто".split()
HUNDREDS = "сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот".split()
WORD_VALUES = {word: i for i, word in enumerate(ONES)}
WORD_VALUES.update({word: i * 10 for i, word in enumerate(TENS, 2)})
WORD_VALUES.update({word: i * 100 for i, word in enumerate(HUNDREDS, 1)})
WORD_VALUES.update({"одна": 1, "одну": 1, "две": 2, "полтора": 1.5, "полмиллиона": 500_000,
                    "сотку": 100, "полтинник": 50, "десятку": 10})
WORD_VALUES.update({"восьми": 8, "десяти": 10, "двух": 2, "трех": 3, "трёх": 3, "пяти": 5, "трехсот": 300, "трёхсот": 300})

SCALE_WORDS = "тысяча тысячи тысячу тысяч тыщу тыщи миллион миллиона миллионов лям ляма лямов сотен".split()
NUMBER_WORD = "(?:" + "|".join(sorted([*WORD_VALUES, *SCALE_WORDS], key=len, reverse=True)) + ")"
WORD_PRICE = re.compile(rf"\b{NUMBER_WORD}(?: +{NUMBER_WORD})*(?: +{CURRENCY})?\b", re.I)
COMPOUND = re.compile(rf"(?:{NUMBER}{SPACE})?(?:миллион|млн|лям) +{NUMBER}(?: +тысяч)?\b", re.I)
REVERSE = re.compile(rf"\b(?:тысяч[иу]?|тыщ[иу]?|рублей) +(?:за +)?{NUMBER}", re.I)
MASK = re.compile(r"<[^>\n]+>|\\u[0-9a-fA-F]{4}|https?://\S+")


def candidates(text):
    # Замена на пробелы сохраняет индексы срезов в исходном сообщении.
    masked = MASK.sub(lambda match: " " * len(match.group()), text)
    spans = set()
    for pattern in (MONEY, WORD_PRICE, COMPOUND, REVERSE):
        for match in pattern.finditer(masked):
            start, end = match.span()
            if masked[start:end] == text[start:end]:
                if re.search(r"т\.\s*р$", match.group(), re.I) and masked[end:end + 1] == ".":
                    end += 1
                spans.add((start, end))
    outer = []
    for start, end in sorted(spans, key=lambda span: (span[0], -span[1])):
        if not outer or end > outer[-1][1]:
            outer.append((start, end))
    starts = {a for a, _ in outer}
    options = []
    for start, end in outer:
        separator = re.match(r"\s*(?:[-–—]|до)\s*", masked[end:], re.I)
        if not separator or end + separator.end() not in starts:
            options.append((start, end))
    return options


def amount(price):
    prefix = REVERSE.fullmatch(price)
    if prefix:
        number = re.search(NUMBER, price).group()
        return amount(number) * (1 if price.lower().startswith("руб") else 1000)
    total = part = 0
    last_scale = 1
    for token in re.findall(rf"{NUMBER}|[а-яёa-z]+", price.lower()):
        if token[0].isdigit():
            groups = re.split("[.,]", re.sub(r"[\s'’]", "", token))
            millions = re.search(r"млн|миллион|лям", price, re.I)
            if len(groups) > 1 and (len(groups[-1]) != 3 or (len(groups) == 2 and millions)):
                part += float("".join(groups[:-1]) + "." + groups[-1])
            else:
                part += float("".join(groups))
        elif token.startswith(("мил", "мл", "лям")) or token in {"м", "кк"}:
            last_scale = 1_000_000
            total += (part or 1) * last_scale
            part = 0
        elif token.startswith(("тыс", "тыщ", "тыр")) or token in {"т", "к", "k", "тр"}:
            last_scale = 1_000
            total += (part or 1) * last_scale
            part = 0
        elif token == "сотен":
            part = (part or 1) * 100
        else:
            part += WORD_VALUES.get(token, 0)
    if last_scale == 1_000_000 and 0 < part < 1000:
        part *= 1000  # «миллион двести»
    return total + part


def choose(offers):
    if not offers:
        return "NONE"
    # «12 тысяч» и «13» в одном торге обычно означают 12 000 и 13 000.
    reference = max(amount(price) for price, _ in offers)

    def key(offer):
        price, probability = offer
        value = amount(price)
        if value and re.fullmatch(r"\d+(?:[.,]\d+)?", price) and reference / value > 100:
            for scale in (1000, 1_000_000):
                if 0.1 * reference <= value * scale <= 10 * reference:
                    value *= scale
                    break
        return value, probability

    return max(offers, key=key)[0]


EXTRA_UNIT = re.compile(
    r"\s*(?:/\s*(?:месяц|мес|сутки|час|м2|м²)|"
    r"тысч|тыч|тисяч|тисич|тис|тыш|тиш|лур|лимон(?:а|ов)?|мр)\b", re.I
)
MILLIONS = re.compile(r"млн|мил|лям", re.I)
THOUSANDS = re.compile(r"\s*(?:т\.?\s*р|тыс|тысяч|[кт])\b", re.I)


def complete_price(price, messages):
    if price == "NONE":
        return price
    forms = set()
    for message in messages:
        if message["side"] or price not in message["text"]:
            continue
        text = message["text"]
        for start, end in candidates(text):
            if text[start:end] != price:
                continue
            unit = EXTRA_UNIT.match(text, end)
            if not unit and MILLIONS.search(price) and price[-1].isdecimal():
                unit = THOUSANDS.match(text, end)
            forms.add(text[start:unit.end()] if unit else price)
    return forms.pop() if len(forms) == 1 else price
