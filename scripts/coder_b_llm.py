#!/usr/bin/env python3
"""Task 2 — LLM-assisted second coder (coder B) for the pilot (codebook v0.2).

Coder B is produced by an LLM (GPT-5 Codex) reading each document's
`text_transformer` — the *same* field human coder A sees, with no access to
metadata, gold labels, or coder A — and applying codebook v0.2 (frame axis §3/§4,
stance axis §5, security elements §6, edge cases §7).

This file IS the audit record: the LABELS dict below is the verbatim set of
decisions. Running it validates each label via `pilot_coding_lib.save_label`
(so the codebook's structural rules are machine-enforced) and writes them into
`pilot_sample_coder_B_v0.2.xlsx`, then emits a provenance JSON.

DISCLOSURE: because coder B is an LLM, the resulting Krippendorff's alpha measures
human-vs-LLM agreement, NOT two-human reliability. This must be reported as such.

STATUS: COMPLETE — `LABELS` contains the blind v0.2 Coder LLM pass over all 220
documents. Coder A re-codes blind to v0.1 in parallel; the two are joined on
`doc_id` for IRR (codebook §9/§10).

Entry schema (codebook §11), built with E():
  primary_frame : security | energy_geopolitical | scientific | ethical_moral |
                  economic | lifestyle_behavioural | OFF_TOPIC | NO_FRAME
  stance        : PRO_ACTION | FATALIST | NEUTRAL   (omit -> auto NA for non-frames)
  e1/e2/e3      : security elements (only for primary_frame="security"; else auto na)
  conf          : high | medium | low
  bflag         : a §11 boundary_flag, or None
  notes         : DENIAL | NON_ENGLISH_RESIDUAL | QUOTED_NOT_ENDORSED |
                  IRONY_SUSPECTED | FRAGMENT | None
  rationale     : <= 2 sentences citing the words/phrases that drove the codes

Usage:
  python3 scripts/coder_b_llm.py                       # apply to coder_B v0.2 workbook
  python3 scripts/coder_b_llm.py --require-complete     # hard-fail unless all 220 coded
  python3 scripts/coder_b_llm.py --dump-json data/coding/pilot/coder_B_llm_labels_v0.2.json
  python3 scripts/coder_b_llm.py --dump-jsonl data/coding/pilot/coder_B_llm_labels_v0.2.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import DS518.scripts.common as C  # noqa: E402
import DS518.scripts.pilot_coding_lib as L  # noqa: E402

TASK = "task2_coder_b_llm"
CODER_MODEL = "GPT-5 Codex"
CODEBOOK_VERSION = "v0.2"
SYSTEM_PROMPT_SHA256 = "c4871349270a45762a89f6bdc681187d6217de77d32f4fba7cf042dc1ea15982"
TEMPERATURE_REQUESTED = 0
TEMPERATURE_EFFECTIVE = "not exposed by the interactive Codex runtime"


def E(primary_frame, stance=None, e1=None, e2=None, e3=None,
      conf="medium", bflag=None, notes=None, rationale=None) -> dict:
    """Compact constructor for one coder-B v0.2 label (keeps LABELS readable)."""
    return {
        "primary_frame": primary_frame, "stance": stance,
        "E1_threat": e1, "E2_referent": e2, "E3_measures": e3,
        "confidence": conf, "boundary_flag": bflag,
        "notes": notes, "rationale": rationale,
    }


# doc_id -> E(...). Decisions use only doc_id + text_transformer from the blank
# coder-B v0.2 workbook; coder-A and v0.1 labels were not consulted.
LABELS: dict[str, dict] = {
    "hh22zs6": E("NO_FRAME", conf="high", notes="DENIAL", rationale="Pure climate denial argues that CO2 is life and warming evidence is fabricated."),
    "hk81z1z": E("OFF_TOPIC", conf="high", rationale="Hair-care advice about soap bars contains no climate, energy, or environmental framing."),
    "hkf7mcy": E("OFF_TOPIC", conf="low", notes="FRAGMENT", rationale="The reactive phrase about being too far gone has no standalone topical referent."),
    "hnodh3p": E("scientific", "NEUTRAL", conf="high", rationale="Corrects attribution by distinguishing drought causation from climate-amplified drought patterns."),
    "hzd7ise": E("OFF_TOPIC", conf="high", notes="FRAGMENT", rationale="Hostile reactive text has no standalone climate, energy, or environmental content."),
    "i0suq2r": E("scientific", "NEUTRAL", conf="high", rationale="Uses carbon-isotope evidence to attribute rising atmospheric CO2 to fossil carbon."),
    "i5bx8xq": E("lifestyle_behavioural", "PRO_ACTION", conf="high", rationale="Urges search-engine use and immediate tree planting as practical personal action."),
    "i5ivau7": E("energy_geopolitical", "PRO_ACTION", conf="high", rationale="Frames war, hostile energy suppliers, price shocks, and fossil-fuel transition as strategic leverage."),
    "i8ruibr": E("scientific", "NEUTRAL", conf="medium", notes="IRONY_SUSPECTED", rationale="Discusses carbon properties and CO2 injection while apparently mocking carbon-footprint logic."),
    "ifeymjp": E("OFF_TOPIC", conf="low", notes="FRAGMENT", rationale="The trolley-problem analogy lacks a standalone climate, energy, or environmental referent."),
    "il5y01v": E("NO_FRAME", conf="low", rationale="Extinction is environmental and existential, but the short question supplies no substantive frame."),
    "ipxm2ne": E("OFF_TOPIC", conf="high", notes="FRAGMENT", rationale="A bare request to add state abbreviations is unintelligible without thread context."),
    "is8f5t6": E("NO_FRAME", conf="high", notes="DENIAL", rationale="Accepts climate change but purely denies human causation without a substantive frame."),
    "itxe1xd": E("OFF_TOPIC", conf="low", notes="FRAGMENT", rationale="The reference to unspecified existential risks is not intelligible as a standalone environmental claim."),
    "iykiw8d": E("OFF_TOPIC", conf="high", notes="FRAGMENT", rationale="A bare reaction has no standalone substantive content."),
    "iyydqiw": E("scientific", "NEUTRAL", conf="high", rationale="Evaluates biodiversity evidence, causal attribution, and interactions among land use, climate, and renewables."),
    "hdnl3pf": E("ethical_moral", "PRO_ACTION", conf="high", rationale="Assigns responsibility to major polluters to assist nations that contributed little to the problem."),
    "hk1go0n": E("ethical_moral", "PRO_ACTION", conf="medium", notes="IRONY_SUSPECTED", rationale="Sarcastically condemns coal kickbacks and political indecency through a climate-future reference."),
    "hor3zwr": E("OFF_TOPIC", conf="high", rationale="The color of grass is not a climate, energy, or environmental argument."),
    "hr4d6ne": E("OFF_TOPIC", conf="low", notes="FRAGMENT", rationale="The question about stopping China lacks any explicit climate, energy, or environmental referent."),
    "i050sl0": E("scientific", "NEUTRAL", conf="high", rationale="Explains that global warming raises the likelihood of heavy rain and subsequent flooding."),
    "i1d20e3": E("lifestyle_behavioural", "PRO_ACTION", conf="high", rationale="Calls for restricting water-intensive food production and consumption during drought."),
    "i3y6y3x": E("scientific", "PRO_ACTION", conf="high", rationale="Uses quantified warming increments and uncertain thresholds to argue that every avoided increment matters."),
    "i4pnvza": E("lifestyle_behavioural", "PRO_ACTION", conf="medium", rationale="Evaluates civil-disobedience strategy and urges climate activists toward more effective collective practice."),
    "i9tdnxt": E("economic", "PRO_ACTION", conf="high", rationale="Attributes expensive EVs to punitive import tariffs and proposes price competition through tariff removal."),
    "igvht9n": E("OFF_TOPIC", conf="high", rationale="Generic advice about elected officials contains no climate, energy, or environmental content."),
    "ik53fnu": E("OFF_TOPIC", conf="low", notes="FRAGMENT", rationale="The hope that unspecified water reaches Lake Mead is reactive and lacks standalone framing."),
    "ild727u": E("OFF_TOPIC", conf="low", notes="FRAGMENT", rationale="Sarcasm about unspecified events being normal is unintelligible without thread context."),
    "isdsk6v": E("ethical_moral", "PRO_ACTION", conf="high", rationale="Places moral responsibility for planetary outcomes on Lula and explicitly hopes he acts."),
    "iuqq1hh": E("ethical_moral", "NEUTRAL", conf="medium", bflag="ETHICAL_VS_LIFESTYLE", rationale="Rejects unfair assignment of systemic responsibility to individuals and their lifestyles."),
    "j0hy116": E("OFF_TOPIC", conf="high", rationale="Global income distribution and economic growth are discussed without a climate or environmental hook."),
    "j1p2aaa": E("NO_FRAME", conf="medium", rationale="Acknowledges emissions mitigation through analogy but provides no identifiable substantive frame."),
    "heyclco": E("lifestyle_behavioural", "PRO_ACTION", conf="high", rationale="Advocates smaller wooden sailboats as a lower-impact transport practice."),
    "hjrxbtc": E("economic", "PRO_ACTION", conf="high", rationale="Leads with carbon taxes and market incentives affecting prices, corporate profits, and local production."),
    "hl0os99": E("scientific", "NEUTRAL", conf="high", rationale="Reports recorded tornado occurrence and distinguishes tornadoes from common waterspouts."),
    "hl3i8sa": E("OFF_TOPIC", conf="low", notes="FRAGMENT", rationale="A hopeful reaction to unspecified industries lacks standalone climate or environmental content."),
    "hmdk3n1": E("lifestyle_behavioural", "PRO_ACTION", conf="medium", rationale="Asks how to participate beyond petition signing and seeks practical collective action."),
    "hqa3axu": E("OFF_TOPIC", conf="high", rationale="A reaction to a fictional alien scene is unrelated to climate or the environment."),
    "hsrucd4": E("ethical_moral", "PRO_ACTION", conf="medium", rationale="Attributes delayed climate action to corporations and urges public pressure for politicians to do right."),
    "hsxlim3": E("OFF_TOPIC", conf="high", rationale="A comment about animal fighting contains no climate, energy, or environmental argument."),
    "hsy3d2u": E("OFF_TOPIC", conf="high", rationale="An insult within an animal-fighting argument contains no environmental framing."),
    "hues0wl": E("OFF_TOPIC", conf="high", rationale="A methodological claim about foreign-policy expertise has no climate or energy nexus."),
    "hufkph7": E("OFF_TOPIC", conf="high", notes="FRAGMENT", rationale="A bare disagreement reaction has no standalone topical content."),
    "hul6x13": E("OFF_TOPIC", conf="high", rationale="Judicial-system commentary contains no climate, energy, or environmental framing."),
    "hzzcnu0": E("OFF_TOPIC", conf="low", notes="FRAGMENT", rationale="A source-quality reaction lacks a standalone topic."),
    "i0kylo0": E("scientific", "NEUTRAL", conf="medium", rationale="Corrects a conceptual claim about regenerative agriculture and animal husbandry."),
    "i22orf4": E("energy_geopolitical", "PRO_ACTION", conf="high", rationale="Presents energy diversification and decentralized supply as the central policy solution."),
    "i3ah5n1": E("OFF_TOPIC", conf="high", notes="FRAGMENT", rationale="Hostile reference to an unspecified nature claim is not intelligible without context."),
    "i3b0128": E("ethical_moral", "PRO_ACTION", conf="medium", rationale="Assigns responsibility to finance, politicians, and oil firms while condemning media misdirection."),
    "i4yi7ni": E("energy_geopolitical", "PRO_ACTION", conf="medium", rationale="Frames gas-station evolution into charging infrastructure as a feasible transition."),
    "i591h16": E("scientific", "FATALIST", conf="high", rationale="Describes tipping points and feedback loops as guaranteed, unstoppable, and unadaptable once crossed."),
    "i5i86m0": E("lifestyle_behavioural", "PRO_ACTION", conf="high", rationale="Uses city comparisons to favor public transit over private-car travel."),
    "i5w291d": E("scientific", "NEUTRAL", conf="high", rationale="States human industrial activity accelerates observed planetary heating and appeals to scientific certainty."),
    "i62ki90": E("OFF_TOPIC", conf="high", notes="FRAGMENT", rationale="A hostile famine wish contains no standalone environmental referent."),
    "i62mefw": E("OFF_TOPIC", conf="low", notes="FRAGMENT", rationale="Opposition to an unspecified suicide or protest is unintelligible without context."),
    "i6nfqlt": E("OFF_TOPIC", conf="medium", rationale="Vegan food affordability is discussed without an explicit environmental or climate connection."),
    "i6xcvx9": E("energy_geopolitical", "PRO_ACTION", conf="high", bflag="MULTI_FRAME_WITHIN_20PCT", rationale="Rejects diet as sufficient and centers EVs and renewable energy supply as climate solutions."),
    "icc6cod": E("energy_geopolitical", "PRO_ACTION", conf="high", rationale="Assesses China's coal and renewable capacity build-out as a feasible long-term energy transition."),
    "iecqms9": E("OFF_TOPIC", conf="low", notes="FRAGMENT", rationale="The Koch reference lacks an explicit climate, energy, or environmental claim."),
    "iedtq9y": E("OFF_TOPIC", conf="low", notes="FRAGMENT", rationale="A reaction about an unnamed person's opinion and dated link lacks standalone topical content."),
    "ifj3r54": E("OFF_TOPIC", conf="high", rationale="Discussion of autism and vaccine evidence is unrelated to climate or the environment."),
    "igf2mmy": E("OFF_TOPIC", conf="high", notes="FRAGMENT", rationale="A bare agreement has no standalone substantive content."),
    "ih5u0b0": E("OFF_TOPIC", conf="high", notes="FRAGMENT", rationale="Praise for an unspecified idea is unintelligible without thread context."),
    "ij2quk7": E("OFF_TOPIC", conf="medium", rationale="A domestic-content rule for cars is stated without an explicit climate or energy connection."),
    "ij313ck": E("lifestyle_behavioural", "NEUTRAL", conf="medium", rationale="Invokes desert lawns as a comparable resource-intensive household practice."),
    "ij9pcif": E("energy_geopolitical", "PRO_ACTION", conf="high", rationale="Argues that reliable power during extreme weather requires diversified generation supplies."),
    "ijkcukn": E("OFF_TOPIC", conf="low", notes="FRAGMENT", rationale="Subsidies and profits are criticized without identifying an energy or environmental actor."),
    "ijufoqh": E("scientific", "NEUTRAL", conf="high", rationale="Uses IPCC AR6 evidence to dispute claims that tipping points occur this century."),
    "irgi0ab": E("OFF_TOPIC", conf="low", notes="FRAGMENT", rationale="A claim about unspecified airplane capability lacks standalone topical meaning."),
    "irjcmue": E("OFF_TOPIC", conf="low", notes="FRAGMENT", rationale="Empathy for unnamed people and places has no standalone climate or environmental referent."),
    "iww0vr6": E("OFF_TOPIC", conf="high", notes="FRAGMENT", rationale="The document is empty."),
    "iwzghc9": E("OFF_TOPIC", conf="high", notes="FRAGMENT", rationale="A reaction to an unspecified article has no standalone topic."),
    "ix2f5rd": E("ethical_moral", "NEUTRAL", conf="medium", rationale="Uses an environmental-conference sponsorship to allege organizational hypocrisy."),
    "ix2ho2n": E("ethical_moral", "NEUTRAL", conf="high", rationale="Condemns taking pride in killing another being as morally sick."),
    "ix8mpat": E("OFF_TOPIC", conf="high", rationale="A pop-culture lyric is unrelated to climate or the environment."),
    "iy24s8k": E("lifestyle_behavioural", "PRO_ACTION", conf="high", rationale="Gives detailed household advice on lawns, ground cover, watering, fertilizers, and herbicides."),
    "izuqeb5": E("scientific", "NEUTRAL", conf="high", rationale="Evaluates fusion net-energy claims by comparing laser output with full facility energy costs."),
    "j0bm5hh": E("OFF_TOPIC", conf="high", notes="FRAGMENT", rationale="A reaction about hearing an unspecified claim lacks standalone content."),
    "hbst52n": E("OFF_TOPIC", conf="high", notes="FRAGMENT", rationale="A search-result correction has no climate, energy, or environmental content."),
    "hf3p20v": E("scientific", "NEUTRAL", conf="medium", notes="IRONY_SUSPECTED", rationale="Jokingly proposes orbital solar-radiation blocking as a climate intervention mechanism."),
    "hr79pgx": E("lifestyle_behavioural", "PRO_ACTION", conf="high", rationale="Recommends switching from paper towels to reusable cloth napkins and notes cost savings."),
    "huxhvg9": E("OFF_TOPIC", conf="low", notes="FRAGMENT", rationale="A question about protein normalization and an unspecified study lacks explicit environmental content."),
    "i1adu3u": E("scientific", "PRO_ACTION", conf="high", rationale="Explains CO2 mineralization and storage mechanisms while favoring permanent solid-carbon storage."),
    "i1fzj4r": E("OFF_TOPIC", conf="high", notes="FRAGMENT", rationale="A comparative timing reaction is unintelligible without context."),
    "i2qktgs": E("lifestyle_behavioural", "PRO_ACTION", conf="medium", rationale="Supports practical trash cleanup alongside broader reforms to eliminate waste and plastic."),
    "i6lht2p": E("lifestyle_behavioural", "NEUTRAL", conf="medium", rationale="Describes personal adoption of plant-based meat while becoming vegetarian."),
    "ihoa6qm": E("OFF_TOPIC", conf="high", rationale="A Jim Jones joke is unrelated to climate or the environment."),
    "iki5vcs": E("OFF_TOPIC", conf="high", notes="FRAGMENT", rationale="A generic statement that everything is a racket has no standalone topic."),
    "in4iovo": E("OFF_TOPIC", conf="high", rationale="A bare food preference contains no environmental framing."),
    "iqj7p5e": E("lifestyle_behavioural", "PRO_ACTION", conf="high", rationale="Urges local food growing, sharing, self-sufficiency, reduced meat, and native gardens."),
    "issfro1": E("lifestyle_behavioural", "PRO_ACTION", conf="high", rationale="Frames community, feedback, and collaboration as necessary for sustainable living."),
    "iupb72n": E("OFF_TOPIC", conf="high", rationale="A shampoo-bar product review contains no explicit environmental or climate content."),
    "iuwprl7": E("lifestyle_behavioural", "PRO_ACTION", conf="medium", bflag="ETHICAL_VS_LIFESTYLE", rationale="Evaluates wool as a fashion choice using biodiversity, methane, and animal-abuse consequences."),
    "j0fgqur": E("OFF_TOPIC", conf="high", notes="FRAGMENT", rationale="A website and article-quality complaint does not identify the article's environmental topic."),
    "qi9k8a": E("ethical_moral", "NEUTRAL", conf="high", rationale="Frames fossil politics through deception, dirty tricks, and blame of hydrocarbon interests."),
    "qrvdmw": E("OFF_TOPIC", conf="high", notes="FRAGMENT", rationale="A request to form an unspecified research team has no topical content."),
    "rh2tex": E("lifestyle_behavioural", "PRO_ACTION", conf="medium", rationale="Invites participation in a fellowship on environmentalism, climate, and leadership."),
    "s61aoo": E("ethical_moral", "NEUTRAL", conf="medium", rationale="Poses the moral acceptability of mass death and population reduction as a climate solution."),
    "tgleq8": E("scientific", "NEUTRAL", conf="high", rationale="Reports a measured relationship between land-use emissions and the atmospheric CO2 airborne fraction."),
    "u74te5": E("lifestyle_behavioural", "PRO_ACTION", conf="medium", rationale="Encourages learning from technological imagination while creating broader personal climate-action plans."),
    "ueayir": E("lifestyle_behavioural", "PRO_ACTION", conf="high", rationale="Seeks in-person climate conventions to learn and participate in net-zero efforts."),
    "ufiy1w": E("lifestyle_behavioural", "PRO_ACTION", conf="medium", rationale="Builds and recruits testing for a tool that makes climate articles easier to consume."),
    "uq0rok": E("energy_geopolitical", "FATALIST", conf="high", rationale="Calculates EU generation capacity needed to replace imported gas and doubts the transition pace."),
    "us86a4": E("economic", "NEUTRAL", conf="high", rationale="Markets a rare pre-IPO investment opportunity in a hydrogen boating company."),
    "vh9brf": E("scientific", "NEUTRAL", conf="high", rationale="Requests analyzed climate data and projections of future damage."),
    "wvbl8v": E("scientific", "PRO_ACTION", conf="high", rationale="Seeks additional scientifically validated climate solutions and assumes useful solutions exist."),
    "y7av5j": E("NO_FRAME", conf="high", rationale="The wildfire-policy question is on-topic but contains none of the six substantive frames."),
    "yp8n5r": E("ethical_moral", "NEUTRAL", conf="medium", rationale="Names wealthy individuals as major emitters, foregrounding responsibility and blame."),
    "z5xcdl": E("scientific", "NEUTRAL", conf="medium", rationale="Uses a quantified historical natural-warming comparison to challenge present warming claims."),
    "z75iaa": E("OFF_TOPIC", conf="high", notes="FRAGMENT", rationale="A statement of helplessness lacks any standalone climate or environmental referent."),
    "qly263": E("scientific", "NEUTRAL", conf="medium", rationale="Uses case studies to examine how published climate coverage affects policy."),
    "rac7g9": E("scientific", "NEUTRAL", conf="high", rationale="Reports measured effects of tree planting on canopy cover and rural livelihoods."),
    "rdd0ln": E("NO_FRAME", conf="high", rationale="The institutional-management headline is on-topic but supplies no substantive frame."),
    "rk7mrb": E("economic", "PRO_ACTION", conf="medium", rationale="Rejects a politician's claim that climate spending measures are economically risky."),
    "tbslod": E("energy_geopolitical", "NEUTRAL", conf="high", rationale="Frames LNG exports through the Ukraine crisis, supply expansion, and climate constraints."),
    "tuqdhv": E("energy_geopolitical", "NEUTRAL", conf="high", rationale="Centers contested carbon-capture pipeline infrastructure and regional energy policy."),
    "tutifo": E("scientific", "NEUTRAL", conf="high", rationale="Reports new data on Gulf Stream slowing, freshwater imbalance, and a possible collapse threshold."),
    "ud02d8": E("NO_FRAME", conf="high", rationale="Calls for confronting climate denial but provides no substantive frame for the climate issue itself."),
    "uyyt19": E("scientific", "NEUTRAL", conf="medium", rationale="Seeks accessible life-cycle and climate-footprint data to explain product supply chains."),
    "v8dca2": E("scientific", "NEUTRAL", conf="high", rationale="Quantifies domestic emissions decline alongside emissions embodied in exports."),
    "vhei5f": E("scientific", "NEUTRAL", conf="high", rationale="Reports climate-driven mechanisms affecting warm-weather sports and health risks."),
    "vsrtpr": E("energy_geopolitical", "NEUTRAL", conf="high", rationale="Classifies fossil gas and nuclear power within the EU green-energy taxonomy."),
    "xyu65g": E("NO_FRAME", conf="high", notes="QUOTED_NOT_ENDORSED", rationale="Reports legislators seeking a climate emergency declaration without endorsing their securitising frame."),
    "yiyayt": E("scientific", "NEUTRAL", conf="high", rationale="Quantifies forest loss attributed to drought, fire, and insects over a decade."),
    "yk6omb": E("ethical_moral", "PRO_ACTION", conf="high", rationale="Demands accountability from banks for promises they made about climate action."),
    "zvsv2j": E("ethical_moral", "NEUTRAL", conf="high", rationale="Accuses fossil interests of manufacturing social legitimacy through sponsorships."),
    "pukgdk": E("scientific", "PRO_ACTION", conf="high", rationale="Endorses large-scale direct-air carbon removal as necessary for the climate crisis."),
    "qlw1ov": E("scientific", "NEUTRAL", conf="high", rationale="Reports attribution research finding the heat wave virtually impossible without global warming."),
    "qtr4en": E("energy_geopolitical", "NEUTRAL", conf="high", rationale="Reports government auctioning of offshore drilling rights in the Gulf of Mexico."),
    "s11y9h": E("lifestyle_behavioural", "NEUTRAL", conf="high", rationale="Reports a household pet-management rule intended to alter owner behavior."),
    "tj45z6": E("scientific", "NEUTRAL", conf="high", rationale="Reports extreme polar temperature anomalies measured far above normal."),
    "tq72xs": E("scientific", "NEUTRAL", conf="high", rationale="Reports a study attributing suppressed bird populations to ammunition lead poisoning."),
    "u1b7vs": E("ethical_moral", "NEUTRAL", conf="high", rationale="Foregrounds the killing of environmental activists as a growing injustice."),
    "u3jgzg": E("economic", "NEUTRAL", conf="high", rationale="Makes gas prices the headline mechanism and evaluates their climate effects."),
    "uqsl1f": E("scientific", "NEUTRAL", conf="high", rationale="Reports a study correlating pollution reduction with increased Atlantic storm formation."),
    "urz0wh": E("scientific", "NEUTRAL", conf="high", rationale="Reports the discovery of a new snake species."),
    "wh0kxf": E("lifestyle_behavioural", "NEUTRAL", conf="medium", rationale="A how-to title centers household tree-planting practice near a foundation."),
    "wjyi9v": E("scientific", "NEUTRAL", conf="high", rationale="Quantifies flash-flood rainfall and compares it with a historical daily record."),
    "xw6hmt": E("energy_geopolitical", "NEUTRAL", conf="high", rationale="Links renewed coal-fired power generation to record electricity-sector emissions."),
    "y7bqyp": E("lifestyle_behavioural", "PRO_ACTION", conf="high", rationale="Promotes e-bikes and scooters as important everyday transport alternatives."),
    "y82ddm": E("ethical_moral", "NEUTRAL", conf="high", rationale="Frames groundwater contamination through agency knowledge and failure to warn residents."),
    "yv71y0": E("NO_FRAME", conf="medium", rationale="Discusses climate misinformation and manufactured hopelessness without adopting a substantive climate frame."),
    "pq4sk6": E("OFF_TOPIC", conf="high", rationale="A terrorism and synagogue-attack case has no climate or energy connection."),
    "py13mw": E("OFF_TOPIC", conf="high", rationale="Migration and tourism losses from COVID contain no climate or energy framing."),
    "ra1vx0": E("OFF_TOPIC", conf="high", rationale="A prison purchase for an arts center is unrelated to climate or energy."),
    "rhjbw8": E("OFF_TOPIC", conf="high", rationale="EU response to Russian aggression contains no explicit climate or energy nexus."),
    "tnhot8": E("OFF_TOPIC", conf="high", rationale="Space cooperation and the Ukraine stance contain no climate or energy framing."),
    "tv4yfp": E("OFF_TOPIC", conf="high", rationale="European diplomatic proximity to Moscow is discussed without an energy hook."),
    "ucfe51": E("OFF_TOPIC", conf="high", rationale="Ukrainian distrust of Germany's president has no climate or energy framing."),
    "uf6mn4": E("OFF_TOPIC", conf="high", rationale="The translated residence and EU-treaty title is unrelated to climate or energy."),
    "uivjk4": E("OFF_TOPIC", conf="high", rationale="Propaganda about destroying the EU contains no climate or energy nexus."),
    "uznal8": E("energy_geopolitical", "NEUTRAL", conf="high", rationale="Reports approval of cross-border subsea electricity infrastructure between Ireland and France."),
    "vif07c": E("OFF_TOPIC", conf="high", rationale="A swimming championship result is unrelated to climate or energy."),
    "xmcwi5": E("OFF_TOPIC", conf="high", rationale="A book-delivery competition fee has no climate or environmental framing."),
    "xxw8vh": E("OFF_TOPIC", conf="high", rationale="A promotional episode caption is unrelated to climate or energy."),
    "xzdmrm": E("OFF_TOPIC", conf="high", rationale="A historical ethnic and population map has no climate or energy connection."),
    "yefcgo": E("OFF_TOPIC", conf="high", rationale="A journalist's burial and body abduction are unrelated to climate or energy."),
    "zjyv0e": E("OFF_TOPIC", conf="high", rationale="A story about city cats contains no environmental framing."),
    "pqp0hb": E("OFF_TOPIC", conf="high", rationale="A submarine alliance against China contains no climate or energy nexus."),
    "qqous0": E("OFF_TOPIC", conf="high", rationale="A drone attack in Syria contains no climate or energy framing."),
    "rau7u3": E("OFF_TOPIC", conf="high", rationale="Detailed Russia–Ukraine invasion strategy contains no explicit climate or energy hook."),
    "sd49up": E("OFF_TOPIC", conf="high", rationale="A question about US responsibility in Middle Eastern destruction lacks a climate or energy nexus."),
    "ta54p8": E("OFF_TOPIC", conf="high", rationale="A speaker discussing the Ukraine conflict has no climate or energy framing."),
    "tc6re0": E("OFF_TOPIC", conf="high", rationale="Responsibility for the Ukrainian crisis is discussed without a climate or energy hook."),
    "tkd7mn": E("OFF_TOPIC", conf="high", rationale="A counterfactual attack on China's nuclear weapons program is unrelated to climate or energy."),
    "ubbr0y": E("OFF_TOPIC", conf="high", rationale="A proposed Chinese naval base has no climate or energy connection."),
    "ui5yhj": E("OFF_TOPIC", conf="high", rationale="US military power and decline are discussed without a climate or energy hook."),
    "v8id76": E("OFF_TOPIC", conf="high", rationale="China's geopolitical strategy in the Global South contains no energy nexus."),
    "vg8r6h": E("OFF_TOPIC", conf="high", rationale="Western geopolitical influence in Africa is discussed without climate or energy framing."),
    "x5jbp9": E("OFF_TOPIC", conf="high", rationale="Junk sexual solicitation is unrelated to climate or energy."),
    "y0eogy": E("OFF_TOPIC", conf="high", rationale="A profile of Xi Jinping's ideology has no explicit climate or energy hook."),
    "yaysr4": E("OFF_TOPIC", conf="high", rationale="A Ukraine peace proposal contains no climate or energy framing."),
    "yckcb1": E("OFF_TOPIC", conf="high", rationale="Western interests in the Ukraine conflict are discussed without an energy nexus."),
    "yula31": E("OFF_TOPIC", conf="high", rationale="A question about future geopolitical unions has no climate or energy connection."),
    "pplujw": E("energy_geopolitical", "PRO_ACTION", conf="high", rationale="Presents rapid renewable generation expansion as an energy-system success."),
    "q2d91d": E("lifestyle_behavioural", "NEUTRAL", conf="high", rationale="A sustainability podcast centers fashion choices and practice."),
    "q5w47s": E("ethical_moral", "PRO_ACTION", conf="high", rationale="Centers inclusion and underrepresentation of minority groups in climate activism."),
    "r8za5n": E("lifestyle_behavioural", "PRO_ACTION", conf="medium", rationale="An eco-challenge title invites personal sustainable behavior during the holidays."),
    "t9ilxg": E("lifestyle_behavioural", "PRO_ACTION", conf="medium", rationale="Seeks a practical reuse or disposal choice for unused personal-care products."),
    "tkbzd9": E("energy_geopolitical", "PRO_ACTION", conf="high", rationale="Frames planned solar and wind capacity as sufficient to retire coal generation."),
    "tzgror": E("scientific", "NEUTRAL", conf="high", rationale="Asks for evidence about hunting's environmental consequences."),
    "u6caih": E("lifestyle_behavioural", "PRO_ACTION", conf="high", rationale="Urges recurring citizen calls to Congress as collective climate-action practice."),
    "ukrl6k": E("scientific", "NEUTRAL", conf="high", rationale="Compares official electricity-emissions datasets and calculates conflicting emissions factors."),
    "uvzu4z": E("NO_FRAME", conf="medium", rationale="A provocation about sustainability literature is on-topic but gives no discernible substantive frame."),
    "v63u8x": E("lifestyle_behavioural", "PRO_ACTION", conf="high", rationale="Offers a tool that recommends sustainable consumer alternatives."),
    "w70vzc": E("lifestyle_behavioural", "PRO_ACTION", conf="medium", rationale="Recruits community interviews about obstacles to improving climate-related behavior."),
    "yuyqlp": E("lifestyle_behavioural", "NEUTRAL", conf="high", rationale="Asks for evaluation of cultivated meat as a consumption alternative."),
    "zmz58d": E("OFF_TOPIC", conf="high", rationale="NFT mint promotion is unrelated to climate or energy."),
    "znpb6l": E("scientific", "NEUTRAL", conf="high", rationale="Asks a biological mechanism question about hydrogen emissions from livestock digestion."),
    "zx8ery": E("OFF_TOPIC", conf="medium", rationale="Professional-membership comparison contains no explicit climate, energy, or environmental content."),
    "pt0w8b": E("scientific", "NEUTRAL", conf="high", rationale="Reports a measured earthquake magnitude and location."),
    "pz2y3s": E("OFF_TOPIC", conf="high", rationale="Junk cracked-software download promotion is unrelated to climate or energy."),
    "q1ttwp": E("OFF_TOPIC", conf="high", rationale="Russian prison torture reporting has no climate or energy connection."),
    "qmpncs": E("ethical_moral", "NEUTRAL", conf="high", rationale="Frames oil-company climate pledges as deceptive through a dark-secrets and hypocrisy claim."),
    "r1pr47": E("OFF_TOPIC", conf="high", rationale="A video-game world description is unrelated to climate or energy."),
    "r31ti0": E("OFF_TOPIC", conf="high", rationale="A generic Iceland feature title contains no explicit climate, energy, or environmental claim."),
    "s64bt5": E("OFF_TOPIC", conf="high", rationale="A tennis player's deportation is unrelated to climate or energy."),
    "s9hu5l": E("OFF_TOPIC", conf="high", rationale="Video-game item instructions are unrelated to climate or energy."),
    "sg7oe0": E("OFF_TOPIC", conf="high", rationale="Taiwan's response to Chinese pressure has no climate or energy framing."),
    "t65ux7": E("OFF_TOPIC", conf="high", rationale="World Bank programs in Russia and Belarus are mentioned without a climate or energy hook."),
    "t9qeor": E("OFF_TOPIC", conf="high", rationale="Ceasefire talks and regime change contain no climate or energy framing."),
    "u0nbno": E("OFF_TOPIC", conf="high", rationale="Chornobyl staff rotation reporting contains no explicit climate or energy frame."),
    "u693m1": E("OFF_TOPIC", conf="high", rationale="Military preparation in Ukraine contains no climate or energy hook."),
    "u8qkuy": E("OFF_TOPIC", conf="high", rationale="Junk gift-card promotion is unrelated to climate or energy."),
    "u8rzcr": E("OFF_TOPIC", conf="high", rationale="Travel sanctions against Canadian officials contain no climate or energy nexus."),
    "u8x03f": E("OFF_TOPIC", conf="high", rationale="Donbas military operations contain no climate or energy framing."),
    "uomdem": E("OFF_TOPIC", conf="high", rationale="War refugees and crimes allegations contain no climate or energy hook."),
    "v4sxeq": E("OFF_TOPIC", conf="high", rationale="Football-event disorder and national image are unrelated to climate or energy."),
    "vd5qs9": E("OFF_TOPIC", conf="high", rationale="War casualty reporting contains no climate or energy framing."),
    "vi5eze": E("scientific", "NEUTRAL", conf="high", rationale="Reports an earthquake's human toll and geographic location as an environmental event."),
    "vivrzb": E("OFF_TOPIC", conf="high", rationale="Political and military developments in Ukraine have no climate or energy hook."),
    "vmbzwc": E("OFF_TOPIC", conf="high", rationale="Humanitarian border-aid politics in Syria contain no climate or energy framing."),
    "wimfzs": E("OFF_TOPIC", conf="high", rationale="Reaction to an Amnesty Ukraine report contains no climate or energy hook."),
    "wsi735": E("OFF_TOPIC", conf="high", rationale="A travel-app policy dispute is unrelated to climate or energy."),
    "wu81on": E("OFF_TOPIC", conf="high", rationale="A censorship allegation in Pakistan has no climate or energy connection."),
    "xelmkh": E("OFF_TOPIC", conf="high", rationale="A military espionage arrest contains no climate or energy framing."),
    "y2qzkm": E("energy_geopolitical", "NEUTRAL", conf="high", rationale="Frames a US request through the timing of an OPEC+ supply decision."),
    "y4cfj6": E("OFF_TOPIC", conf="high", rationale="Catastrophic NATO–Russia conflict language has no climate or energy nexus."),
    "ygkxns": E("OFF_TOPIC", conf="high", rationale="A nuclear-war remark is outside the climate and energy scope."),
    "zcxap7": E("OFF_TOPIC", conf="high", rationale="A wartime appeal for unity through winter lacks explicit climate or energy framing."),
}


def _apply(wb_path, doc_id: str, e: dict):
    return L.save_label(
        wb_path, doc_id, e["primary_frame"],
        stance=e.get("stance"),
        E1_threat=e.get("E1_threat"), E2_referent=e.get("E2_referent"),
        E3_measures=e.get("E3_measures"),
        confidence=e.get("confidence"), boundary_flag=e.get("boundary_flag"),
        rationale=e.get("rationale"), notes=e.get("notes"),
    )


def _canonical_record(doc_id: str, e: dict) -> dict:
    """Return the exact Job-2 schema with binding defaults materialised."""
    clean, warnings = L.validate(
        e["primary_frame"], e.get("stance"),
        e.get("E1_threat"), e.get("E2_referent"), e.get("E3_measures"),
        e.get("confidence"), e.get("boundary_flag"), e.get("notes"),
    )
    if warnings:
        raise ValueError(f"{doc_id}: incomplete label: {warnings}")
    return {
        "doc_id": doc_id,
        "primary_frame": clean["primary_frame"],
        "stance": clean["stance"],
        "E1_threat": clean["E1_threat"],
        "E2_referent": clean["E2_referent"],
        "E3_measures": clean["E3_measures"],
        "confidence": clean["confidence"],
        "boundary_flag": clean["boundary_flag"],
        "rationale": e.get("rationale"),
        "notes": clean["notes"],
    }


def _write_jsonl_atomic(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(tmp, path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Apply LLM coder-B v0.2 labels to workbook B")
    ap.add_argument("--workbook", default="data/coding/pilot/pilot_sample_coder_B_v0.2.xlsx")
    ap.add_argument("--provenance", default="data/coding/pilot/coder_B_provenance_v0.2.json")
    ap.add_argument("--dump-json", default=None, help="also write labels as JSON to this path")
    ap.add_argument("--dump-jsonl", default=None,
                    help="write canonical Job-2 records as JSONL in workbook order")
    ap.add_argument("--require-complete", action="store_true",
                    help="fail unless every workbook doc has a coder-B label")
    args = ap.parse_args(argv)

    run_id = C.gen_run_id()
    log = C.JsonLogger("data/logs/%s.log" % TASK, run_id, TASK)

    wb_path = C.resolve(args.workbook)
    if not wb_path.exists():
        raise SystemExit(
            f"{wb_path} not found. Mint the v0.2 workbooks first:\n"
            "  python3 scripts/pilot_coding_lib.py mint-workbooks")
    workbook_docs = {d.doc_id for d in L.load_docs(wb_path)}
    label_ids = set(LABELS)

    extra = label_ids - workbook_docs
    if extra:
        raise SystemExit(f"{len(extra)} labels reference unknown doc_ids: {sorted(extra)[:10]}")
    missing = workbook_docs - label_ids

    if not LABELS:
        print(f"LABELS is empty — v0.2 LLM coding pass is DEFERRED. 0/{len(workbook_docs)} coded.")
        print("Populate LABELS in scripts/coder_b_llm.py (E(...) per doc_id), then re-run.")
        log.info("noop_empty_labels", n_workbook=len(workbook_docs))
        return 0

    if missing:
        msg = (f"{len(missing)} workbook docs have no coder-B label yet "
               f"(coverage {len(label_ids)}/{len(workbook_docs)}): {sorted(missing)[:10]}")
        if args.require_complete:
            raise SystemExit(msg)
        log.warn("incomplete_coverage", n_missing=len(missing))
        print("WARNING:", msg)

    counts: dict[str, int] = {}
    stance_counts: dict[str, int] = {}
    confidence_counts: dict[str, int] = {}
    all_warnings: list[str] = []
    for doc_id, e in LABELS.items():
        warns = _apply(wb_path, doc_id, e)
        pf = e["primary_frame"]
        counts[pf] = counts.get(pf, 0) + 1
        rec = _canonical_record(doc_id, e)
        stance_counts[rec["stance"]] = stance_counts.get(rec["stance"], 0) + 1
        conf = rec["confidence"]
        confidence_counts[conf] = confidence_counts.get(conf, 0) + 1
        all_warnings += [f"{doc_id}: {w}" for w in warns]
    log.info("applied", n=len(LABELS), counts=counts, n_warnings=len(all_warnings))

    prov = {
        "run_id": run_id,
        "task": TASK,
        "coder": "B",
        "coder_type": "LLM",
        "model": CODER_MODEL,
        "model_version_note": "Exact deployment snapshot is not exposed by the interactive Codex runtime.",
        "temperature_requested": TEMPERATURE_REQUESTED,
        "temperature_effective": TEMPERATURE_EFFECTIVE,
        "system_prompt_sha256": SYSTEM_PROMPT_SHA256,
        "system_prompt_hash_scope": ("Exact UTF-8 bytes of the initiating v0.2 user prompt "
                                     "and operator instructions."),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "codebook_version": CODEBOOK_VERSION,
        "coded_field": "text_transformer (same as human coder A)",
        "independence": "no access to coder A, gold labels, or document metadata",
        "blind_to_v0.1": True,
        "disclosure": ("Krippendorff's alpha vs coder A measures HUMAN-vs-LLM agreement, "
                       "not two-human reliability; report as such."),
        "n_workbook_docs": len(workbook_docs),
        "n_labelled": len(LABELS),
        "coverage_complete": not missing,
        "frame_counts": counts,
        "stance_counts": stance_counts,
        "confidence_counts": confidence_counts,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "n_soft_warnings": len(all_warnings),
    }
    output_artifacts = {
        "workbook": {
            "path": str(wb_path),
            "sha256": hashlib.sha256(wb_path.read_bytes()).hexdigest(),
        }
    }
    if args.dump_json:
        dump_path = C.resolve(args.dump_json)
        C.write_json_atomic({did: _canonical_record(did, e) for did, e in LABELS.items()},
                            dump_path)
        output_artifacts["json"] = {
            "path": str(dump_path),
            "sha256": hashlib.sha256(dump_path.read_bytes()).hexdigest(),
        }
    if args.dump_jsonl:
        dump_jsonl_path = C.resolve(args.dump_jsonl)
        workbook_order = [d.doc_id for d in L.load_docs(wb_path)]
        records = [_canonical_record(did, LABELS[did]) for did in workbook_order]
        _write_jsonl_atomic(records, dump_jsonl_path)
        output_artifacts["jsonl"] = {
            "path": str(dump_jsonl_path),
            "sha256": hashlib.sha256(dump_jsonl_path.read_bytes()).hexdigest(),
        }
    prov["output_artifacts"] = output_artifacts
    C.write_json_atomic(prov, C.resolve(args.provenance))

    print("coder B (v0.2) applied:", counts)
    print(f"coverage: {len(LABELS)}/{len(workbook_docs)} · soft warnings: {len(all_warnings)}")
    print("provenance ->", args.provenance)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
