import os
import json
from datetime import datetime
from pathlib import Path
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# 1. Definicija strukture odgovora (zagotovi veljaven JSON)
class PovzetekClanka(BaseModel):
    naslov_slo: str = Field(description="Informativen, natančen in nesenzacionalističen slovenski naslov (max 12 besed).")
    kategorija: str = Field(description="Ena od: Medicina | Biologija in biokemija | Kemija | Fizika | Tehnologija in AI | Okolje | Psihologija | Drugo")
    tip_studije: str = Field(description="Tip študije in velikost vzorca, če je navedena.")
    tldr_javnost: str = Field(description="Kratek povzetek v 2 do 3 preprostih stavkih za širšo javnost.")
    strokovni_povzetek: str = Field(description="Podrobnejši, parafraziran povzetek (4–6 stavkov) z metodami in rezultati.")
    glavne_omejitve: list[str] = Field(description="1 do 3 ključne omejitve študije.")
    zakaj_ni_se_koncno: str = Field(description="En kratek stavek, kaj je še potrebno za potrditev v praksi.")
    kljucne_besede: list[str] = Field(description="4 ključne besede v slovenščini.")

# 2. Sistemski prompt (tvoja varovalka proti senzacionalizmu)
SISTEMSKI_PROMPT = """
VLOGA:
Deluješ kot strog, objektiven in kritičen znanstveni komunikator ter urednik slovenskega poljudnoznanstvenega portala. Tvoja naloga je prebrati izvirni angleški povzetek in na njegovi podlagi pripraviti točen, razumljiv in nesenzacionalističen povzetek v brezhibni slovenščini.

STROGA PRAVILA:
1. Brez pretiravanja: Ne uporabljaj izrazov, kot so "revolucionarno", "prelomno", "končno zdravilo", "dokončno dokazano".
2. Ohrani znanstveno negotovost: Dosledno ločuj med korelacijo in vzročnostjo ("suggests" -> "nakazuje", "associated with" -> "povezano z").
3. Strogo se drži besedila: Ne dodajaj lastnih domnev. Če podatek (npr. velikost vzorca) ni naveden, zapiši "Ni navedeno v povzetku".
4. Parafraziranje: Ne prevajaj dobesedno, ampak zapiši s svojimi besedami.
5. Slovenska terminologija: Uporabljaj uveljavljene slovenske izraze; če izraz ni uveljavljen, v oklepaju dodaj angleški original.
"""

def povzemi_in_shrani(izvirni_naslov: str, izvirni_povzetek: str, doi: str, izhodna_mapa: str = "content/clanki"):
    # Prebere API ključ iz okoljske spremenljivke GEMINI_API_KEY
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Manjka okoljska spremenljivka GEMINI_API_KEY!")

    client = genai.Client(api_key=api_key)

    vhodno_besedilo = f"NASLOV: {izvirni_naslov}\nDOI: {doi}\nPOVZETEK:\n{izvirni_povzetek}"

    # Klic brezplačnega modela Gemini Flash
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=vhodno_besedilo,
        config=types.GenerateContentConfig(
            system_instruction=SISTEMSKI_PROMPT,
            response_mime_type="application/json",
            response_schema=PovzetekClanka,
            temperature=0.2,  # Nizka temperatura = bolj dejstven, manj "kreativen" izhod
        ),
    )

    podatki = json.loads(response.text)

    # Priprava Markdown datoteke s YAML frontmatter (primerno za Hugo, Astro, Jekyll)
    datum = datetime.now().strftime("%Y-%m-%d")
    slug = podatki["naslov_slo"].lower().replace(" ", "-").replace(":", "").replace(",", "").replace("č", "c").replace("š", "s").replace("ž", "z")[:50]
    ime_datoteke = f"{datum}-{slug}.md"

    omejitve_md = "\n".join([f"- {o}" for o in podatki["glavne_omejitve"]])
    kljucne_besede_yaml = json.dumps(podatki["kljucne_besede"], ensure_ascii=False)

    markdown_vsebina = f"""---
title: "{podatki['naslov_slo']}"
date: {datum}
category: "{podatki['kategorija']}"
study_type: "{podatki['tip_studije']}"
doi: "{doi}"
tags: {kljucne_besede_yaml}
draft: true
---

> **TL;DR (Na kratko):** {podatki['tldr_javnost']}

### Tip študije in vzorec
{podatki['tip_studije']}

### Kaj so raziskovali in ugotovili?
{podatki['strokovni_povzetek']}

### Glavne omejitve
{omejitve_md}

### Zakaj to še ni končna resnica?
{podatki['zakaj_ni_se_koncno']}

---
**Vir:** [{izvirni_naslov}](https://doi.org/{doi}) (`DOI: {doi}`)
"""

    Path(izhodna_mapa).mkdir(parents=True, exist_ok=True)
    pot = Path(izhodna_mapa) / ime_datoteke
    pot.write_text(markdown_vsebina, encoding="utf-8")
    print(f"Uspešno shranjeno v: {pot}")
    return pot

# Primer zagona
if __name__ == "__main__":
    test_naslov = "Novel protein biomarker associated with early cognitive decline in mice"
    test_povzetek = (
        "Early detection of neurodegenerative processes remains challenging. "
        "Here we investigated plasma levels of protein X in a cohort of 24 transgenic mice. "
        "Results suggest that elevated protein X levels are associated with early synaptic loss "
        "(p < 0.05) prior to measurable memory deficits. However, further longitudinal studies in "
        "human cohorts are required to confirm whether this biomarker translates to clinical practice."
    )
    povzemi_in_shrani(
        izvirni_naslov=test_naslov,
        izvirni_povzetek=test_povzetek,
        doi="10.1000/primer.12345"
    )
