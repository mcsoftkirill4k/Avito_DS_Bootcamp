"""Generate span and NONE contrasts based on RuModernBERT error review."""

import json
import random
from collections import Counter

from .generate import ROOT, parse

# (Source cases, seller question, buyer offer, seller question, buyer distractor)
CASES = {
    "Goods": [
        (
            (2988, 3047),
            "Какую цену за комплект предложите?",
            "[offer*|{plain}] устроит?",
            "Какой артикул на коробке?",
            "[model|{plain}]",
        ),
        (
            (3210, 3579),
            "Почём готовы взять?",
            "Готов купить за [offer*|{plain} р].",
            "Сколько деталей в заказе?",
            "В партии [quantity|{plain}] штук. Назовите цену.",
        ),
        (
            (3748,),
            "Что по цене блока питания?",
            "За сам блок предложу [offer*|{short}].",
            "С какой сетью будете использовать?",
            "У меня сеть на [voltage|{short}] вольт, подойдёт?",
        ),
        (
            (3943,),
            "Готовы купить сам аппарат?",
            "На [duration|10] месяцев в рассрочку, за аппарат дам [offer*|{plain}₽].",
            "На какой срок нужна рассрочка?",
            "До [duration|{short}] недель. Почём сам аппарат?",
        ),
        (
            (3588, 3908),
            "Ваше предложение за инструмент?",
            "[offer*|{plain}] и заберу сегодня.",
            "Какая максимальная длина поместится?",
            "[dimension|{plain}] мм, если с чехлом.",
        ),
    ],
    "Transport": [
        (
            (3037, 3158),
            "Какую цену предлагаете за машину?",
            "[offer*|{short}] реально договориться?",
            "Какой пробег готовы рассмотреть?",
            "[mileage|{short}] тыс км реально рассмотреть. Какая цена?",
        ),
        (
            (3049, 3077),
            "По какой цене готовы взять мотоцикл?",
            "[offer*|{dotted}] и сегодня приеду.",
            "Какой зазор в спецификации?",
            "В инструкции написано [dimension|{decimal}] мм, это нормально?",
        ),
        (
            (3003, 3023),
            "Сколько даёте за автомобиль?",
            "[offer*|{short}] наличными могу.",
            "На что меняемся?",
            "На квадроцикл модели [model|{short}], обмен без доплаты.",
        ),
        (
            (3178, 5813),
            "Какое предложение по цене авто?",
            "Готов дать [offer*|{grouped}₽], могу подъехать вечером.",
            "Что хотите узнать об объявлении?",
            "В карточке [listing_price|{grouped}₽]. Это цена без колёс?",
        ),
        (
            (3129,),
            "Какую сумму предлагаете?",
            "Цифру [withdrawn_offer|{higher}] написал ошибочно. Предлагаю [offer*|{short}], по ней готов приехать.",
            "Какой пробег вас устроит?",
            "Цифру [mileage|{higher}] написал ошибочно. Максимум [mileage|{short}] тыс км. Сколько просите?",
        ),
    ],
    "Realty": [
        (
            (3198,),
            "Какой бюджет на покупку?",
            "[offer*|{decimal}] млн это максимум.",
            "Какой метраж у кухни вам нужен?",
            "Хватит [area|{decimal}] м², назовите ставку.",
        ),
        (
            (3283, 3391),
            "Какую сумму готовы предложить?",
            "[offer*|{grouped}] готовы рассмотреть?",
            "Что видели у другого застройщика?",
            "У другого застройщика цена [other_price|{grouped}], а ваша какая?",
        ),
        (
            (3426, 3490),
            "Есть предложение по ставке?",
            "Могу платить [offer*|{plain}₽] в месяц.",
            "Дополнительно нужен залог.",
            "Залог [secondary_fee|{plain}₽] правильно понял? А ставка какая?",
        ),
        (
            (3485, 4985),
            "В какой бюджет надо уложиться?",
            "Бюджет до [offer*|{decimal} млн] за участок, интересует от [area|6] соток.",
            "Участок какой площади нужен?",
            "До [area|{short}] соток, цена какая?",
        ),
        (
            (4409, 4586),
            "Сколько можете дать с учётом ремонта?",
            "Налом могу предложить [offer*|{decimal} мл], ремонт сделаю сам.",
            "Какой был бюджет у прошлого покупателя?",
            "Сосед говорил, что предлагал [other_price|{decimal} мл]. Какие у вас условия?",
        ),
    ],
    "Services": [
        (
            (3115, 3509),
            "Во сколько оцениваете работу?",
            "Думал примерно [offer*|{short}] выйдет за весь заказ.",
            "К которому часу нужна доставка?",
            "Думал к [time|{time}] утра, вечером неудобно.",
        ),
        (
            (4824,),
            "Сколько готовы платить за страницу каталога?",
            "По [offer*|{short}р] за страницу, всего [quantity|100] страниц.",
            "Сколько страниц будет в каталоге?",
            "[quantity|{short}] страниц, а по цене сколько за страницу?",
        ),
        (
            (5092, 3449),
            "Что хотите предложить нам на выкуп и почём?",
            "Кроссовер, мотор [engine|2.0], пробег [mileage|105], за машину хочу [offer*|{short}] тыс.",
            "Какая модель нужна для подбора запчасти?",
            "Модели [model|{short}], мотор [engine|2.0]. Сколько будет стоить поиск?",
        ),
        (
            (5572, 6399),
            "По стоимости сеанса как вам удобно?",
            "За сеанс могу [offer*|{plain}р], длительность [duration|60] минут устраивает.",
            "На сколько времени вас записать?",
            "На [duration|{short}] минут, а цену сеанса подскажите.",
        ),
        (
            (3516, 5166),
            "Какой предел по смете за работу?",
            "В другом сервисе видел за [other_price|{higher}], но за вашу работу могу [offer*|{short}].",
            "Уже нашли исполнителя?",
            "Да, нашёл другого за [other_price|{short}], у вас заказ отменяю.",
        ),
    ],
}


def main():
    rng = random.Random(641)
    rows = []
    for vertical, families in CASES.items():
        for family, (source_ids, q1, a1, q2, a2) in enumerate(families):
            group = f"bert_errors_{vertical.lower()}_{family}"
            for k in range(25):
                n = 13000 + 1250 * k + 11 * family
                fmt = dict(
                    plain=n,
                    short=30 + k,
                    higher=80 + k,
                    grouped=f"{n * 10:,}".replace(",", " "),
                    dotted=f"{n * 10:,}".replace(",", "."),
                    decimal=f"{1 + k // 8},{1 + k % 8}",
                    time=f"{8 + k % 12}:{15 + 15 * (k // 12):02}",
                )
                pair = f"{group}_{k}"
                for j, (question, answer) in enumerate(((q1, a1), (q2, a2))):
                    payload, candidates = parse([question, answer.format(**fmt)])
                    rng.shuffle(candidates)
                    for i, c in enumerate(candidates, 1):
                        c["choice_id"] = i
                        assert (
                            payload[c["message_index"]]["text"][c["start"] : c["end"]]
                            == c["text"]
                        )
                    gold = [c for c in candidates if c["is_target"]]
                    assert len(gold) == 1 - j
                    rows.append(
                        dict(
                            chat_id=f"{pair}_{j}",
                            pair_id=pair,
                            template_group=group,
                            partition="bert_errors_" + vertical.lower(),
                            vertical=vertical,
                            source_error_indices=source_ids,
                            payload=payload,
                            candidates=candidates,
                            target=gold[0]["text"] if gold else "NONE",
                            target_choice=gold[0]["choice_id"] if gold else 0,
                        )
                    )
    assert Counter(r["vertical"] for r in rows) == {v: 250 for v in CASES}
    assert len({tuple(m["text"] for m in r["payload"]) for r in rows}) == 1000
    (ROOT / "bert_error_1000.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8"
    )


if __name__ == "__main__":
    main()
