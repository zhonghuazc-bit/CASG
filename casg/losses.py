"""损失函数：把分布指标（P/D/sigma）与目标值的偏差聚合成标量。

论文 3.4 节正式式为相对偏差式（``pdsigma01``）：对 P、D 各取权重 1，对 sigma 取权重 0.1，
偏差均用 ``|x - target| / target``。本模块将其参数化，内置常用变体并支持自定义。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Union

from .schema import DistributionTargets

# 不可用于损失的指标
_SKIP = {"n"}


@dataclass
class LossTerm:
    """单个损失项：``weight * |metric - target|``，``mode`` 决定是否相对化。"""

    metric: str
    target: float
    weight: float = 1.0
    mode: str = "relative"  # relative | absolute

    def value(self, metrics: Mapping[str, float]) -> float:
        if self.metric not in metrics:
            raise KeyError(f"损失项引用了不存在的指标: {self.metric}")
        x = float(metrics[self.metric])
        dev = abs(x - self.target)
        if self.mode == "relative":
            if self.target == 0:
                raise ValueError(f"相对损失的目标值不能为 0（metric={self.metric}）")
            dev = dev / abs(self.target)
        elif self.mode != "absolute":
            raise ValueError(f"未知损失项 mode: {self.mode}")
        return self.weight * dev


@dataclass
class LossFunction:
    """可调用损失：或由若干 :class:`LossTerm` 组合，或包装一个自定义函数。"""

    name: str
    terms: List[LossTerm] = field(default_factory=list)
    func: Callable[[Mapping[str, float]], float] = field(default=None, repr=False)

    def __call__(self, metrics: Mapping[str, float]) -> float:
        if self.func is not None:
            return float(self.func(metrics))
        return float(sum(t.value(metrics) for t in self.terms))

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "terms": [{"metric": t.metric, "target": t.target,
                       "weight": t.weight, "mode": t.mode} for t in self.terms],
        }

    @classmethod
    def from_dict(cls, obj: Dict) -> "LossFunction":
        return cls(
            name=str(obj.get("name", "custom")),
            terms=[LossTerm(
                metric=str(t["metric"]),
                target=float(t["target"]),
                weight=float(t.get("weight", 1.0)),
                mode=str(t.get("mode", t.get("deviation", "relative"))),
            ) for t in obj.get("terms", [])],
        )


def _pair_loss(name: str, targets: DistributionTargets, weights: Dict[str, float]) -> LossFunction:
    terms = [
        LossTerm("P", targets.P, weights.get("P", 1.0), "relative"),
        LossTerm("D", targets.D, weights.get("D", 1.0), "relative"),
        LossTerm("sigma", targets.sigma, weights.get("sigma", 1.0), "relative"),
    ]
    return LossFunction(name=name, terms=terms)


def builtin_losses(targets: DistributionTargets) -> Dict[str, LossFunction]:
    """返回内置损失族（基于给定分布目标）。"""
    return {
        "equal": _pair_loss("equal", targets, {"P": 1.0, "D": 1.0, "sigma": 1.0}),
        "pdsigma01": _pair_loss("pdsigma01", targets, {"P": 1.0, "D": 1.0, "sigma": 0.1}),
        "prio_P": _pair_loss("prio_P", targets, {"P": 10.0, "D": 1.0, "sigma": 1.0}),
        "prio_D": _pair_loss("prio_D", targets, {"P": 1.0, "D": 10.0, "sigma": 1.0}),
        "prio_sigma": _pair_loss("prio_sigma", targets, {"P": 1.0, "D": 1.0, "sigma": 10.0}),
    }


LossLike = Union[str, LossFunction, Callable[[Mapping[str, float]], float], Dict]


def load_loss_config(path: Union[str, "Path"]) -> LossFunction:
    """从 JSON 配置文件构造损失函数。

    配置格式与 :meth:`LossFunction.from_dict` 一致，另可携带 ``label`` 字段用于说明，
    读取时忽略。随包提供的配置位于 ``casg/loss_configs/``，可用 :func:`builtin_config_path`
    取到其路径::

        from casg.losses import load_loss_config, builtin_config_path
        loss = load_loss_config(builtin_config_path("pdsigma01"))
    """
    import json
    from pathlib import Path as _Path

    with _Path(path).open(encoding="utf-8") as f:
        obj = json.load(f)
    obj.pop("label", None)
    return LossFunction.from_dict(obj)


def builtin_config_path(name: str) -> "Path":
    """返回随包损失配置的绝对路径，``name`` 不带 ``.json`` 后缀。"""
    from pathlib import Path as _Path

    p = _Path(__file__).resolve().parent / "loss_configs" / f"{name}.json"
    if not p.exists():
        available = sorted(x.stem for x in p.parent.glob("*.json"))
        raise FileNotFoundError(f"未找到损失配置 {name!r}；可用: {available}")
    return p


def resolve_loss(loss: LossLike, targets: DistributionTargets) -> LossFunction:
    """把损失名 / 字典 / 可调用对象统一解析为 :class:`LossFunction`。

    * ``str``：内置名（``equal`` / ``pdsigma01`` / ``prio_P`` / ``prio_D`` / ``prio_sigma``）
    * ``dict``：``{"name": .., "terms": [...]}``，与 :meth:`LossFunction.from_dict` 一致
    * :class:`LossFunction`：原样返回
    * 其它可调用对象：包装为单次调用（不做相对化处理）
    """
    if isinstance(loss, LossFunction):
        return loss
    if isinstance(loss, str):
        if loss.endswith(".json"):
            return load_loss_config(loss)
        table = builtin_losses(targets)
        if loss not in table:
            raise KeyError(f"未知损失名 {loss!r}；可用: {sorted(table)}")
        return table[loss]
    if isinstance(loss, dict):
        return LossFunction.from_dict(loss)

    if callable(loss):
        return LossFunction(name=getattr(loss, "__name__", "custom"), func=loss)

    raise TypeError(f"无法解析损失: {type(loss).__name__}")
