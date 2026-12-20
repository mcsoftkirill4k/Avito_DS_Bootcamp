"""Generate paired, candidate-annotated dialogues from reviewed error patterns."""

import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path("runs/synthetic")
ROOT.mkdir(parents=True, exist_ok=True)
MARKUP = re.compile(r"\[(?P<role>[a-z_]+)(?P<target>\*)?\|(?P<text>[^\[\]]+)\]")


def example(vertical, source, positive, negative, amounts):
    return vertical, source, positive, negative, amounts


SMALL = (25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80)
MID = (850, 1200, 1300, 1400, 1650, 1800, 2200, 2400, 2700, 3150, 3900, 4700)
LARGE = (230, 260, 310, 340, 385, 430, 490, 530, 610, 680, 720, 790)

# Each pair keeps the salient numbers and changes the reason they appear.
PARTITIONS = {
    "offer_vs_listing": [
        example(
            "Goods",
            (3450, 4623),
            (
                "Ещё продаётся, могу отправить.",
                "Готов забрать за [offer*|{n}], если отправите.",
                "Спасибо, подумаю.",
            ),
            (
                "Ещё продаётся, могу отправить.",
                "В объявлении цена [listing_price|{n}], правильно?",
                "Да, карточка актуальная.",
            ),
            MID,
        ),
        example(
            "Realty",
            (4331, 4623),
            (
                "Сдаю на долгий срок. Какой у вас бюджет?",
                "Могу [offer*|{n} тыс] в месяц. С парковкой будет удобно.",
                "Не получится, спасибо.",
            ),
            (
                "В объявлении всё расписано.",
                "Я правильно читаю, цена в объявлении [listing_price|{n} тыс] в месяц? А парковка есть?",
                "Да, ставка указана верно.",
            ),
            SMALL,
        ),
    ],
    "offer_vs_discount_or_delivery": [
        example(
            "Goods",
            (3342, 4574, 5754, 6508),
            (
                "Забрать можно сегодня.",
                "За [offer*|{n} рублей] куплю, если можно подъехать вечером.",
                "Сегодня на месте.",
            ),
            (
                "Забрать можно сегодня.",
                "Можете скинуть [discount|{n} рублей] с указанной цены?",
                "Такой скидки не будет.",
            ),
            MID,
        ),
        example(
            "Goods",
            (5754, 6508),
            (
                "Могу отправить через Авито.",
                "Предлагаю [offer*|{n} руб.] за товар, доставку оплачу отдельно.",
                "Понял вас.",
            ),
            (
                "Могу отправить через Авито.",
                "Доставка выйдет [delivery|{n} руб.]? Хочу понять стоимость пересылки.",
                "Зависит от пункта выдачи.",
            ),
            MID,
        ),
    ],
    "offer_revision_and_max": [
        example(
            "Transport",
            (3129, 3729, 4001, 5279, 6232),
            (
                "Предлагайте. Машина пока в продаже.",
                "Сейчас могу [offer|{n}] тыс.",
                "Я подумаю.",
                "Поднял бюджет, готов дать [offer*|{hi}] тыс.",
                "Не устроит.",
            ),
            (
                "Предлагайте. Машина пока в продаже.",
                "Сейчас могу [offer*|{n}] тыс.",
                "Я подумаю.",
                "Можете выставить хоть [listing_price|{hi}] тыс., моя цена та же.",
                "Понял.",
            ),
            LARGE,
        ),
        example(
            "Goods",
            (3129,),
            (
                "Назовите свою цену.",
                "[withdrawn_offer|{hi}] могу дать.",
                "Подтвердите сумму?",
                "Опечатался, [withdrawn_offer|{hi}] отменяю. Моё предложение [offer*|{n}].",
                "Подумаю.",
            ),
            (
                "Назовите свою цену.",
                "[offer|{n}] могу дать.",
                "Подтвердите сумму?",
                "Подтверждаю, могу подняться до [offer*|{hi}], если заберу сегодня.",
                "Подумаю.",
            ),
            MID,
        ),
        example(
            "Goods",
            (3945, 4062, 4521),
            (
                "Продаю весь комплект.",
                "Если всё работает, дам [offer*|{hi}].",
                "Проверка на месте.",
                "А за [offer|{n}] отдадите без проверки?",
                "Нет.",
            ),
            (
                "Продаю весь комплект.",
                "В другом магазине видел за [other_price|{hi}].",
                "А мне сколько предлагаете?",
                "За [offer*|{n}] готов забрать весь комплект.",
                "Нет.",
            ),
            MID,
        ),
    ],
    "short_reply_with_context": [
        example(
            "Transport",
            (3452, 3937, 4415, 4485, 6448, 6574),
            (
                "Сколько можете предложить за машину?",
                "[offer*|{n}]",
                "Ниже своей цены пока не хочу.",
            ),
            (
                "Какой пробег вы считаете допустимым?",
                "[mileage|{n}]",
                "Понял, у этой машины пробег меньше.",
            ),
            LARGE,
        ),
        example(
            "Services",
            (3115, 4824, 5572),
            (
                "Что готовы заплатить за один слайд?",
                "Думал примерно [offer*|{n}р] за слайд, нужно [quantity|12] слайдов.",
                "По такой цене пока не беру заказы.",
            ),
            (
                "На сколько слайдов рассчитываете?",
                "Думал примерно [quantity|{n}] слайдов, к [date|12] числу.",
                "Успею, если пришлёте текст.",
            ),
            SMALL,
        ),
        example(
            "Realty",
            (3741, 5780, 6439),
            (
                "Какую ставку предложите за месяц?",
                "Готов на [offer*|{n} в месяц], заселюсь [date|15] числа.",
                "Можно обсудить.",
            ),
            (
                "Какого числа хотите заехать?",
                "Готов [date|{n}] числа, заселюсь вечером.",
                "Можно обсудить.",
            ),
            tuple(range(15, 27)),
        ),
    ],
    "model_quantity_and_money": [
        example(
            "Transport",
            (3449, 4705, 5092, 6574),
            (
                "Что за машина и за какую цену готовы отдать?",
                "Лансер [model|10], пробег [mileage|{hi}] тыс., готов продать за [offer*|{n} тыс]",
                "Дорого для выкупа.",
            ),
            (
                "Что предлагаете на обмен?",
                "Лансер [model|10], пробег [mileage|{hi}] тыс., у прошлого владельца был [mileage|{n}] тыс.",
                "Спасибо, обмен не интересует.",
            ),
            LARGE,
        ),
        example(
            "Goods",
            (5679, 4824, 6497),
            (
                "Есть фары от моделей 2105 и 2107.",
                "За [model|2105] дам [offer|{n}], за [model|2107] могу [offer*|{hi} руб.]",
                "Пока забронированы.",
            ),
            (
                "Есть фары от моделей 2105 и 2107.",
                "Под [model|2105] с артикулом [model|{n}] и под [model|2107] с артикулом [model|{hi}] есть в наличии?",
                "Осталась только одна.",
            ),
            MID,
        ),
    ],
    "exact_span": [
        example(
            "Goods",
            (3911, 4768, 5813),
            (
                "Какую сумму предлагаете?",
                "За [offer*|{n} тыс.руб] готов купить.",
                "Не продаю за такую цену.",
            ),
            (
                "По чём смотрите аналогичные?",
                "В другом магазине видел за [other_price|{n} тыс.руб], а ваша цена какая?",
                "Указал в карточке.",
            ),
            LARGE,
        ),
        example(
            "Realty",
            (3863, 6213),
            (
                "Аренда, коммуналка отдельно.",
                "Готов на [offer*|{n}+ ку], если сдаёте надолго.",
                "Подумаю.",
            ),
            (
                "Аренда, коммуналка отдельно.",
                "В объявлении ставка [listing_price|{n}+ ку], всё верно?",
                "Всё верно.",
            ),
            SMALL,
        ),
        example(
            "Transport",
            (4889, 5870, 3233),
            (
                "Сколько у вас денег на покупку?",
                "Готов дать [offer*|{word}].",
                "Думаю, я пока подожду.",
            ),
            (
                "Есть предложения по цене?",
                "Другой продавец просил [other_price|{word}]. У вас сколько?",
                "У меня цена в карточке.",
            ),
            tuple(range(12)),
        ),
        example(
            "Goods",
            (3675, 4829, 4931, 6482),
            (
                "Сколько готовы предложить?",
                "Могу [offer*|{n} тиш] за комплект.",
                "Нет, спасибо.",
            ),
            (
                "Есть условия по размерам?",
                "Да, ширина [dimension|{n} мм] максимум, сколько будет стоить?",
                "Надо посмотреть.",
            ),
            LARGE,
        ),
    ],
    "service_budget_and_schedule": [
        example(
            "Services",
            (3115, 5572),
            (
                "Какой бюджет на чистку дивана?",
                "За работу могу [offer*|{n}], по времени подстроюсь.",
                "Уточните материал обивки.",
            ),
            (
                "Сколько минут можете ждать мастера?",
                "Минут [duration|{n}] смогу, по цене подскажите отдельно.",
                "Уточните адрес.",
            ),
            SMALL,
        ),
        example(
            "Services",
            (4824, 5572),
            (
                "Сеанс длится час. Какая ставка вас устроит?",
                "За сеанс могу [offer*|{n} руб.], записаться хочу после [time|17].",
                "Вечером мест мало.",
            ),
            (
                "После сеанса есть скидка на парковку?",
                "Если парковка стоит [secondary_fee|{n} руб.], напишите цену самого сеанса отдельно.",
                "Парковку уточню.",
            ),
            MID,
        ),
        example(
            "Services",
            (4824, 5139),
            (
                "Какую цену за одну карточку рассматриваете?",
                "За карточку могу [offer*|{n} рублей], в каждой до [quantity|4] слайдов.",
                "По такой цене только если есть шаблон.",
            ),
            (
                "Сколько карточек с товарами уже подготовили?",
                "Готовых [quantity|{n}] карточек, в каждой до [quantity|4] слайдов. Сколько возьмёте за переделку?",
                "Надо посмотреть.",
            ),
            SMALL,
        ),
        example(
            "Services",
            (3115, 5780),
            (
                "За какую цену закажете замену потолка?",
                "По всей работе думал уложиться в [offer*|{n} тыс], можем без подсветки.",
                "Смету надо пересчитать.",
            ),
            (
                "Какой метраж потолка посчитать?",
                "По всей квартире думал около [area|{n} м²], можете без подсветки посчитать?",
                "Смету надо пересчитать.",
            ),
            SMALL,
        ),
    ],
    "long_turn_context": [
        example(
            "Transport",
            (3233, 3937, 5092),
            (
                "Машина ещё у меня. Какой у вас бюджет?",
                "<VOICE> добрый день я еду на работу на выходных буду в городе у меня уже [quantity|3] машины в доставке хочу ещё одну если состояние хорошее то могу за неё [offer*|{n} тыс] пробег до [mileage|{hi}] тысяч если удобно напишу вечером",
                "Понял. Будет удобно после обеда.",
            ),
            (
                "Машина ещё у меня. Какой пробег рассматриваете?",
                "<VOICE> добрый день я еду на работу на выходных буду в городе у меня уже [quantity|3] машины в доставке хочу ещё одну если состояние хорошее то пробег до [mileage|{n} тыс] меня устраивает а цену можете назвать если удобно напишу вечером",
                "Цена в карточке.",
            ),
            LARGE,
        ),
        example(
            "Services",
            (3115, 4824),
            (
                "Можно сделать портрет, масло на холсте.",
                "Есть примеры уже готовых? По сроку не горит.",
                "Да, пришлю. Заказов сейчас много, но время есть.",
                "По бюджету думал в райне [offer*|{n}] выйдет, размер не принципиален.",
                "Могу предложить другой материал.",
            ),
            (
                "Можно сделать портрет, масло на холсте.",
                "Есть примеры уже готовых? По сроку не горит.",
                "Да, пришлю. Какого размера хотите?",
                "Думал в райне [dimension|{n}] сантиметров по длинной стороне, материал не принципиален. А по цене как?",
                "Зависит от материала.",
            ),
            SMALL,
        ),
    ],
}
WORDS = (
    "сто двадцать тысяч",
    "двести десять тысяч",
    "триста семьдесят тысяч",
    "четыреста пятьдесят тысяч",
    "пятьсот шестьдесят тысяч",
    "семьсот тысяч",
    "восемьсот двадцать тысяч",
    "девятьсот тысяч",
    "миллион ровно",
    "миллион сто тысяч",
    "миллион двести тысяч",
    "полтора миллиона",
)


def parse(messages, starts_with_seller=True):
    payload, candidates = [], []
    for index, marked in enumerate(messages):
        seller = (index % 2 == 0) == starts_with_seller
        parts, cursor, offset = [], 0, 0
        for match in MARKUP.finditer(marked):
            prefix, span = marked[cursor : match.start()], match["text"]
            start = offset + len(prefix)
            parts.extend((prefix, span))
            offset = start + len(span)
            cursor = match.end()
            candidates.append(
                dict(
                    text=span,
                    message_index=index,
                    start=start,
                    end=offset,
                    role=match["role"],
                    is_target=bool(match["target"]),
                )
            )
        payload.append(dict(side=seller, text="".join(parts) + marked[cursor:]))
    return payload, candidates


def generate():
    rng = random.Random(20261221)
    manifest, seen = {}, set()
    for partition, templates in PARTITIONS.items():
        records = []
        for template_index, (vertical, sources, first, second, amounts) in enumerate(
            templates
        ):
            group = f"{partition}_{template_index}"
            for n in amounts:
                pair = f"{group}_{n}"
                for side, messages in enumerate((first, second)):
                    payload, candidates = parse(
                        [
                            message.format(
                                n=n,
                                hi=n + (25 if n < 800 else 350),
                                word=WORDS[n % len(WORDS)],
                            )
                            for message in messages
                        ]
                    )
                    key = tuple((m["side"], m["text"]) for m in payload)
                    assert key not in seen, key
                    seen.add(key)
                    rng.shuffle(candidates)
                    for index, c in enumerate(candidates, 1):
                        msg = payload[c["message_index"]]
                        assert (
                            not msg["side"]
                            and msg["text"][c["start"] : c["end"]] == c["text"]
                        )
                        c["choice_id"] = index
                    gold = [c for c in candidates if c["is_target"]]
                    assert len(gold) <= 1
                    records.append(
                        dict(
                            chat_id=f"synthetic_v3_{pair}_{side}",
                            pair_id=pair,
                            template_group=group,
                            partition=partition,
                            vertical=vertical,
                            source_error_indices=sources,
                            payload=payload,
                            candidates=candidates,
                            target=gold[0]["text"] if gold else "NONE",
                            target_choice=gold[0]["choice_id"] if gold else 0,
                        )
                    )
        with (ROOT / f"{partition}.jsonl").open("w", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
        manifest[partition] = dict(
            dialogues=len(records),
            templates=len(templates),
            targets=dict(
                Counter("price" if r["target_choice"] else "NONE" for r in records)
            ),
        )
    (ROOT / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    (ROOT / "train_v3.jsonl").write_text(
        "".join(
            (ROOT / f"{partition}.jsonl").read_text(encoding="utf-8")
            for partition in manifest
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    generate()
