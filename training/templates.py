import random, csv, json
from pathlib import Path

rng = random.Random(741)
pick = rng.choice
r = rng.randint


def make(k):
    v = pick(["Services", "Realty", "Goods", "Transport"])
    a = r(12, 950) * 10
    b = a + r(1, 10) * 10
    yes = pick(
        [
            "Больше {} не потяну",
            "А за {} договоримся?",
            "У меня есть {}",
            "Бюджет до {}",
            "Готов заплатить {}",
            "Если за {}, то беру",
            "Могу {} предложить",
        ]
    )
    if k == 1:
        v = "Services"
        u = pick(
            [
                "слайд",
                "час",
                "метр",
                "выезд",
                "смену",
                "занятие",
                "урок",
                "рейс",
                "заказ",
            ]
        )
        p = str(a) + pick(["р", " руб", " рублей", ""])
        q = pick(
            [
                "Нужно завтра",
                "По работе уточню",
                "Здравствуйте, есть заказ",
                "Подскажите, пожалуйста",
            ]
        )
        if r(0, 2):
            return (
                v,
                [
                    q,
                    "Какой бюджет?",
                    pick(
                        [
                            f"За {u} {p}, всего {r(2, 90)} шт. Норм?",
                            f"{p} за {u}, сможете к {r(8, 21)}:00?",
                            f"На всё {p}, работа на {r(2, 12)} часов",
                            yes.format(p),
                        ]
                    ),
                ],
                p,
            )
        return (
            v,
            [
                q,
                f"Берём {a} за {u}",
                pick(
                    [
                        f"Можете в {r(8, 20)}:30? А по цене уступите?",
                        f"Объем {r(12, 750)} м². Сколько будет?",
                        f"Там {r(80, 320)} градусов максимум, размер {r(10, 55)}х{r(60, 99)}.",
                    ]
                ),
            ],
            "NONE",
        )
    if k == 2:
        v = "Realty"
        p = pick(
            [
                f"{r(2, 17)},{r(1, 9)} млн",
                f"{r(20, 130)} тысяч",
                f"{r(2, 9)} {r(100, 999)} 000",
            ]
        )
        q = f"Квартира {r(21, 100)} м², {r(1, 18)} этаж, ещё доступна?"
        if r(0, 3):
            return (
                v,
                [
                    q,
                    "Да. Вы рассматриваете?",
                    yes.format(p),
                    "Ниже цены из объявления не отдам",
                ],
                p,
            )
        return (
            v,
            [
                q,
                f"Да, цена {p}",
                f"А если без комиссии? Нас {r(2, 6)}, заезд {r(1, 28)} числа",
            ],
            "NONE",
        )
    if k == 3:
        v = "Transport"
        q = f"{pick(['Лансер 10', 'ВАЗ 2112', 'Пежо 206', 'Прадо 120', 'БМВ 320', 'Мазда 6'])} {r(2000, 2024)} года, {r(1, 3)}.{r(0, 9)}, пробег {r(40, 290)} тысяч?"
        p = pick([str(r(250, 980)), str(r(250, 990)) + "к", str(r(250, 999)) + " 000"])
        return (
            v,
            [
                q,
                "Да, всё верно",
                yes.format(p) if r(0, 2) else f"А замена масла на {a} км была?",
            ],
            p,
        )
    if k == 4:
        p = str(b)
        return (
            v,
            [
                yes.format(a),
                "Мало",
                yes.format(p),
                "Нет, хотя бы " + str(b + 100),
                "Тогда спасибо, это предел",
            ],
            p,
        )
    if k == 5:
        return (
            v,
            [
                pick(["Добрый день", "Актуально?", "Заберу сегодня если договоримся"]),
                "Цена " + str(b),
                pick(
                    [
                        f"Скидку {a} сделаете?",
                        f"Доставка обойдётся в {a}?",
                        f"При обмене доплачу {a}",
                        f"Я раньше брал за {a}. Торг возможен?",
                    ]
                ),
            ],
            "NONE",
        )
    p = pick(
        [
            f"{r(1, 90)},{r(1, 9)}к",
            f"{a} РУБ",
            f"{a}₽",
            f"{r(1, 90)} {r(100, 999)} руб",
            f"{r(2, 50)} тыс.",
            f"{a}K",
        ]
    )
    return v, [yes.format(p), "Точно?", "Да, заберу после 18:00"], p


seen = set()
for k, size in enumerate([5000, 4000, 4000, 3000, 2000, 2000], 1):
    with open(f"runs/synthetic/part{k}.csv", "w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["chat_id", "vertical", "payload", "target"])
        i = 0
        while i < size:
            v, msg, t = make(k)
            if k == 3 and "замена масла" in msg[-1]:
                t = "NONE"
            payload = json.dumps(
                [dict(text=s, side=bool(j % 2)) for j, s in enumerate(msg)],
                ensure_ascii=False,
            )
            if payload in seen:
                continue
            assert t == "NONE" or any(t in s for s in msg[::2])
            seen.add(payload)
            w.writerow([f"syn{k}_{i}", v, payload, t])
            i += 1
    print(k, size)
