"""Curated policy terms and their provenance labels."""

POLICY_SEED = {
    "renewables": {
        "solar": "seed", "photovoltaic": "seed", "wind turbine": "seed", "wind power": "expansion",
        "geothermal": "seed", "hydropower": "seed", "hydroelectric": "seed", "biomass": "seed",
        "biofuel": "seed", "bioenergy": "seed", "green hydrogen": "seed", "heat pump": "seed",
        "microgrid": "seed", "electrification": "seed", "renewable": "seed", "renewables": "seed",
        "clean energy": "seed", "offshore wind": "expansion", "onshore wind": "expansion",
        "solar panel": "expansion", "tidal": "expansion", "wave power": "expansion",
        "battery storage": "expansion", "energy storage": "expansion", "grid storage": "expansion",
    },
    "fossil": {
        "coal": "seed", "lignite": "seed", "oil": "seed", "petroleum": "seed", "gasoline": "seed",
        "diesel": "seed", "natural gas": "seed", "lng": "seed", "fracking": "seed", "shale": "seed",
        "drilling": "seed", "pipeline": "seed", "refinery": "seed", "fossil fuel": "seed",
        "hydrocarbon": "seed", "crude oil": "expansion", "petrol": "expansion",
        "gas field": "expansion", "offshore drilling": "expansion", "methane": "expansion",
        "fossil": "expansion", "coal plant": "expansion", "oil rig": "expansion",
    },
    "nuclear": {
        "nuclear": "seed", "fission": "seed", "fusion": "seed", "uranium": "seed", "reactor": "seed",
        "smr": "seed", "small modular reactor": "seed", "atomic": "seed",
        "nuclear power": "expansion", "nuclear plant": "expansion", "plutonium": "expansion",
        "enrichment": "expansion", "meltdown": "expansion", "radioactive": "expansion",
    },
    "security_securitisation": {
        "security": "seed", "threat": "seed", "war": "seed", "invasion": "seed", "sanction": "seed",
        "sanctions": "seed", "embargo": "seed", "nato": "seed", "weaponise": "seed",
        "weaponize": "seed", "defence": "seed", "defense": "seed", "military": "seed",
        "strategic": "seed", "geopolitical": "seed", "national security": "expansion",
        "energy security": "expansion", "energy weapon": "expansion", "deterrence": "expansion",
        "conflict": "expansion", "warfare": "expansion", "aggression": "expansion",
        "existential threat": "expansion",
    },
    "sovereignty": {
        "sovereignty": "seed", "independence": "seed", "autonomy": "seed", "self-sufficient": "seed",
        "self-sufficiency": "seed", "energy independence": "seed", "dependence": "seed",
        "dependency": "seed", "leverage": "seed", "blackmail": "seed", "coercion": "seed",
        "self-reliance": "expansion", "energy dependence": "expansion", "domestic supply": "expansion",
        "strategic autonomy": "expansion", "energy autonomy": "expansion",
    },
    "trade": {
        "import": "seed", "export": "seed", "tariff": "seed", "supply chain": "seed",
        "market": "seed", "opec": "seed", "gazprom": "seed", "price cap": "seed",
        "embargo": "seed (cross-listed)", "import dependence": "expansion",
        "gas import": "expansion", "oil export": "expansion", "trade flow": "expansion",
        "commodity": "expansion", "spot price": "expansion", "wholesale price": "expansion",
    },
    "climate_policy": {
        "carbon tax": "seed", "ets": "seed", "emissions trading": "seed", "net zero": "seed",
        "paris agreement": "seed", "ipcc": "seed", "mitigation": "seed", "adaptation": "seed",
        "decarbonisation": "seed", "decarbonization": "seed", "carbon price": "expansion",
        "carbon pricing": "expansion", "carbon neutral": "expansion", "emission reduction": "expansion",
        "green deal": "expansion", "climate target": "expansion", "carbon budget": "expansion",
        "renewable mandate": "expansion", "feed-in tariff": "expansion",
    },
}
