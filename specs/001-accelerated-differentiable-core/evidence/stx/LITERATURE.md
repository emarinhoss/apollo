# What the APS DPP abstracts and their neighbours say about RMF-driven FRCs

Made on 2026-12-29, before `PROPOSAL.md`, at the owner's request.

**What was read, and how.** The APS sites answer an automated reader with a browser check, which
was not worked around. So no DPP abstract was read on its own page: those below were read as a
search engine quotes them (**q**), or as science.gov copies them from ADS (**c**). That copy held 86
FRC abstracts of the October and November meetings, most of them of 2012 to 2017; few name the
rotating field, and one of those is a simulation of it. The papers were read at the IAEA and OSTI,
whole (**w**) or by their abstract (**a**). **This is not every DPP abstract on FRCs**, and the years
of STX itself, 1998 to 2001, gave none. The thesis is K. E. Miller's, by its own page numbers.

## What it changes

1. **The plasma is supposed to leave the wall.** R. D. Milroy, Phys. Plasmas 8, 2804 (2001) **a**, a
   two-dimensional r-theta model: the field is "an extremely good particle pump, continuously
   sweeping plasma into the FRC from the outer region, and thus evacuating the space near the
   containment vessel wall". A DPP 2005 poster (GP1.68, Hoffman, Guo, Milroy **q**) and one of 2007
   (YP8.16, hybrid simulations; its paper is IAEA FEC 2008, IC/P4-3 **w**) say the same. In T405's
   opening the ions did this. What was wrong is that the edge held the electrons there.
2. **The model that gave 112 uohm m had a supply of plasma.** Thesis p. 118, from the page's
   image: it "adjusts its density profile through stipulation of flow from inner to outer flux
   surfaces and also through a stipulation of a minimum density outside of the separatrix", and
   raises n as the FRC shrinks along its axis. Thesis p. 117: that shrinking is where its rising
   density comes from. T405 holds a fit against 112 and has none of the three.
3. **The field at the edge is an outcome.** NIMROD's RMF runs drive through a boundary made for
   the antenna (DPP 2009, GP8.48 **q**; Phys. Plasmas 17, 062502 (2010) **a**). At the edge of an FRC
   that keeps the field out it is about twice the vacuum's: IAEA FEC 2000, EX8/6 **w**; thesis p. 86.
4. **One resistivity does not describe these plasmas.** IAEA FEC 2004, IC/P6-41 **w**: in TCS the
   edge's is 1.4 to 119 times the inside's (Table 1, the rows read), and a uniform one does not
   give the field profiles. Phys. Plasmas 11 (2004), "edge-driven mode" **a**, the same.
5. **STX itself has more than one figure.** EX8/6 **w** infers "about 60 uohm m" for another shot,
   from its greatest flux and its decay. The thesis has 130 as an upper bound, 112, 85 and 20.

## What it does not change

- **Nobody was found to have fitted a resistivity to an RMF experiment through a simulation**, by
  gradient or otherwise. They match by hand or by a balance of torques (DPP 2012 **q**, TCSU).
- **Fluid models of this kind exist**: E. Sousa and co-workers at AFRL, DPP 2015 (BP12.6), 2016
  (JP10.160) and 2018 (JP11.85) **q**, 2017 (NP11.143) **c**: electrons, ions and neutrals with some
  ionization, and the edge between a field that gets in and one that does not. No abstract
  gives the condition at the wall. The report behind them, AFRL-RQ-ED-TR-2017-0002, was
  refused by its server: **it is the one document most worth getting by hand**.
- The inertia of the electrons matters where omega is not small beside their collision rate
  (Phys. Plasmas 13, 2006, H. Ferrari **a**): 0.7 to 4 at the thin edge here (`edge.py`).

## Added on 2026-12-30: the ripple in the first try

Read as a search engine's account of the abstracts, not the papers. The start's electrons drift past
nearly cold ions at 160 km/s, three times the ions' sound speed; the ripple's frequency, 1.2 to 2.3e7 rad/s, is
of the size of eB/sqrt(me mi) = 2.3e7. That is the lower-hybrid drift instability by its cause and
its frequency; no eigenfunction was compared with a published one.

- Two-fluid runs of an FRC have it: the electrons' azimuthal flow at the edge drives it when
  the ions' gyroradius is resolved, and it is a possible source of anomalous resistivity
  (Two-fluid physics and field reversed configurations, DPP 2006, GI2.3).
- An experiment that looked for it did not find it: TRX-2, density ripple under about 1e-4 where
  theories had 1e-2 (Carlson, Phys. Fluids 30, 1497 (1987)); the electrons' collisions are given
  as the likeliest reason. Another FRC later had magnetic fluctuations in its range (Okada, 1995).
- So a run that resolves it and also carries a fitted resistivity may count the same friction twice.

`docs/rmf-frc-model-assessment.md` quotes "aspects of the FRC formation physics ..." as DPP 2016.
By science.gov that text is of 2017, Sousa and Martin.
