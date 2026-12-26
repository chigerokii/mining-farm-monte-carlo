"""Быстрая версия экономики майнинга: без подписей, хешей и проверки цепочки.

Полная модель в ноутбуке считает один прогон около 15 минут, потому что честно подписывает
транзакции и ищет nonce. На деньги ферм это не влияет: важны только время блока, кто его
нашёл, цена и сложность. Здесь эти величины берутся сразу из нужных распределений.

Запуск: python fast_model.py [число прогонов]
"""
import os
import sys
from multiprocessing import Pool

import numpy as np

DAYS = 1500
FARMS_EH = np.array([10.0, 30.0, 50.0])
START_HASHRATE, START_PRICE = 800, 100_000
SUBSIDY, HALVING = 3.125, 210_000
PRICE_DRIFT, PRICE_SIGMA = 0.0003, 0.025
K = 0.004                                   # как быстро остальная сеть реагирует на маржу
OWN_COST = 12 * 24 * 0.05 * 1000            # USD в сутки на 1 EH/s: 12 Дж/TH, 0,05 USD/кВт·ч
NET_COST = 20 * 24 * 0.06 * 1000            # то же для средней сети: 20 Дж/TH, 0,06 USD/кВт·ч
CAPEX = 10500 / 473 * 1e6                   # USD на 1 EH/s
TX_RATE, TOY_BASE = 0.002, 256
VALID_TX = 0.97                             # 3% транзакций в полной модели недействительны
D0 = START_HASHRATE * 1e18 * 600 / 2**32


def run(seed, drift=PRICE_DRIFT, prices=None):
    """Один прогон. Возвращает баланс ферм (млн USD) по дням, цену, хешрейт и маржу сети."""
    rng = np.random.default_rng(seed)
    own = FARMS_EH.sum()
    bounds = np.cumsum(FARMS_EH)
    balance = -FARMS_EH * CAPEX
    other, difficulty, price = START_HASHRATE - own, D0, START_PRICE
    clock, number, epoch_blocks, epoch_time, fees = 0.0, 1, 0, 0.0, 0.0
    days = DAYS if prices is None else len(prices)
    history = {"balance": np.zeros((days, 3)), "price": np.zeros(days),
               "hashrate": np.zeros(days), "margin": np.zeros(days)}

    for day in range(days):
        price = price * (1 + drift + rng.normal(0, PRICE_SIGMA)) if prices is None else prices[day]
        hashrate = (own + other) * 1e18
        day_end, day_reward, day_blocks = clock + 86400, 0.0, 0
        while clock < day_end:
            reward = SUBSIDY / 2 ** (number // HALVING) + fees
            winner = np.searchsorted(bounds, rng.random() * (own + other), side="right")
            if winner < len(FARMS_EH):
                balance[winner] += reward * price
            tries = rng.geometric(D0 / (TOY_BASE * difficulty))
            block_time = tries * D0 * 2**32 / (TOY_BASE * hashrate)
            count = rng.poisson(TX_RATE * block_time)
            fees = VALID_TX * rng.lognormal(np.log(0.02), 0.8, count).sum() if count else 0.0
            clock += block_time
            epoch_time += block_time
            epoch_blocks += 1
            number += 1
            day_reward += reward
            day_blocks += 1
            if epoch_blocks == 2016:
                difficulty *= min(4, max(0.25, 2016 * 600 / epoch_time))
                epoch_blocks, epoch_time = 0, 0.0

        balance -= FARMS_EH * OWN_COST
        revenue = 86400 * 1e18 / (difficulty * 2**32) * day_reward / day_blocks * price
        margin = (revenue - NET_COST) / NET_COST
        other = max(0, other + K * other * margin)
        history["balance"][day] = balance / 1e6
        history["price"][day], history["hashrate"][day], history["margin"][day] = price, own + other, margin
    return history


def _job(args):
    h = run(*args)
    return h["balance"].astype(np.float32), h["price"][-1]


def many(n, drift, workers=4):
    with Pool(workers) as pool:
        out = pool.map(_job, [(seed, drift) for seed in range(n)], chunksize=5)
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    saved = {}
    for drift in (PRICE_DRIFT, 0.0):
        balance, price = many(n, drift)
        print(f"\nдрейф цены {drift:.2%} в день, прогонов {n}, медианная цена в конце {np.median(price):,.0f} USD")
        for j, eh in enumerate(FARMS_EH):
            paid = (balance[:, :, j] >= 0).any(axis=1)
            day = (balance[paid, :, j] >= 0).argmax(axis=1) + 1
            p10, p50, p90 = np.percentile(balance[:, -1, j], [10, 50, 90])
            half = 1.96 * np.sqrt(paid.mean() * (1 - paid.mean()) / n)
            print(f"  {eh:.0f} EH/s: окупилась в {paid.mean():.1%} ± {half:.1%} прогонов, медианный день {np.median(day):.0f}, "
                  f"баланс в конце P10/P50/P90: {p10:.0f} / {p50:.0f} / {p90:.0f} млн USD")
        saved[f"balance_{drift}"] = balance[:, ::10]
        saved[f"final_{drift}"] = balance[:, -1]
        saved[f"price_{drift}"] = price
        saved[f"paid_{drift}"] = (balance >= 0).any(axis=1)
    os.makedirs("results", exist_ok=True)
    np.savez_compressed("results/fast_model.npz", **saved)
