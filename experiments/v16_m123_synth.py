"""Synthesis Candidates M123 & M1234: Clean MRO Composition of M1..M4 (both full and unseen-weather `_nm`)."""
from __future__ import annotations

from experiments.v16_m1_exact_plant import V16M1ExactPlantPolicy
from experiments.v16_m2_pde_shooting_mpc import V16M2PdeShootingMpcPolicy
from experiments.v16_m3_clean_surgical import V16M3CleanSurgicalPolicy
from experiments.v16_m4_kkt_zone_alloc import V16KktZoneAllocMixin


class V16M123SynthPolicy(V16M1ExactPlantPolicy, V16M2PdeShootingMpcPolicy, V16M3CleanSurgicalPolicy):
    """Combined M1 + M2 + M3 synthesis policy."""

    name = "V16_M123_Synth"


class V16M123NoMemPolicy(V16M123SynthPolicy):
    """Combined M1 + M2 + M3 with `_V14_HOLIDAY_HISTORY` disabled (unseen-station test)."""

    name = "V16_M123_NoMem"
    DISABLE_SHIPPED_WEATHER_MEM: bool = True


class V16M1234SynthPolicy(
    V16KktZoneAllocMixin,
    V16M1ExactPlantPolicy,
    V16M2PdeShootingMpcPolicy,
    V16M3CleanSurgicalPolicy,
):
    """Combined M1 + M2 + M3 + M4 synthesis policy (KKT allocator + NN top-12 + PDE shooting + Clean Surgical)."""

    name = "V16_M1234_Synth"


class V16M1234NoMemPolicy(V16M1234SynthPolicy):
    """Combined M1 + M2 + M3 + M4 with `_V14_HOLIDAY_HISTORY` disabled (primary Kaggle unseen-weather proxy)."""

    name = "M1234_nm"
    DISABLE_SHIPPED_WEATHER_MEM: bool = True
