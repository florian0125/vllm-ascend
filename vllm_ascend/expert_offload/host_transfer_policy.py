"""Integer cost units for native CPU MoE admission."""
from fractions import Fraction
from math import lcm


def planner_cost_units(config, costs):
    """Scale first-route, extra-route, copy and fixed NPU costs to exact integers."""
    if costs is None:
        cpu = Fraction(str(config.balance_cpu_expert_us))
        extra = cpu
        copy = Fraction(str(config.balance_copy_us))
    else:
        cpu = Fraction(costs.first_route_ns, 1000)
        extra = Fraction(costs.extra_route_ns, 1000)
        copy = Fraction(costs.copy_expert_ns, 1000)
    fixed = Fraction(str(getattr(config, "balance_npu_fixed_us", 0.0)))
    scale = lcm(cpu.denominator, extra.denominator, copy.denominator, fixed.denominator)
    return int(cpu * scale), int(extra * scale), int(copy * scale), int(fixed * scale)
