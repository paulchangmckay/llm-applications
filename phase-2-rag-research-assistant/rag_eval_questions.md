# RAG evaluation question set

## CMS: H to AA to four photons

**cms-01** (factual, PDF page 1)

Q: What exotic decay does the CMS analysis look for, and what final state does it produce?

A: A Higgs boson decaying to two hypothetical spin-0 particles A, each decaying to two photons (H to AA to four photons).

**cms-02** (conceptual, PDF page 4)

Q: What makes an event "semi-merged"?

A: One A decays into two separately reconstructed photons, while the two photons from the other A are reconstructed as a single photon-like object, so three photon-like objects are seen.

**cms-03** (numeric, PDF page 5)

Q: How much collision data was analysed, at what energy, and over which years?

A: 138 fb^-1 of proton-proton data at 13 TeV, collected from 2016 to 2018.

**cms-04** (multi-hop, PDF page 3)

Q: Why does this search target A masses between 1 and 15 GeV?

A: It fills the gap between two earlier CMS searches: the fully merged search (0.1 to 1.2 GeV) and the fully resolved search (15 to 62 GeV).

**cms-05** (conceptual, PDF page 7, 8)

Q: Why was a graph neural network chosen over a convolutional network for estimating the mass?

A: It outperformed the CNN, handles rotational symmetries in the deposits through permutation invariance, and uses only crystals with energy, which greatly shrinks the problem compared with large sparse grids.

**cms-06** (numeric, PDF page 8)

Q: How large is the calorimeter image given to the mass regression, and what is it centred on?

A: A 128 x 128 matrix of barrel ECAL crystals centred on the most energetic (seed) crystal of the merged photon candidate.

**cms-07** (conceptual, PDF page 10)

Q: What is "domain continuation" and why is it used here?

A: Single photons are added to training with random negative target masses (-3 to 0 GeV). This reduces bias at the low-mass boundary and lets background photons regressed below zero be removed.

**cms-08** (factual, PDF page 12)

Q: Which physics process is used to check the mass regression against real data?

A: Z boson decays to electron-positron pairs, since electron showers resemble highly merged photon showers.

**cms-09** (conceptual, PDF page 5, 7)

Q: How is the background estimated, and does it rely on simulation?

A: It is modelled entirely from data: shape and yield come from sidebands in the three-photon mass and the 2D A-mass plane. No simulated events describe the background.

**cms-10** (factual, PDF page 18)

Q: Which source of uncertainty dominates the signal extraction?

A: The statistical uncertainty in the background modelling.

**cms-11** (numeric, PDF page 1, 19)

Q: Did the search find new physics, and what limits did it set?

A: No significant excess. Observed 95% CL limits on cross section times branching fraction range from 0.264 pb at 1 GeV to 0.005 pb at 15 GeV.

**cms-12** (comparison, PDF page 19)

Q: Where does this search improve most on ATLAS, and by how much?

A: At mA = 3 GeV, where the observed limit is 100 times more stringent than the previous ATLAS result.

**cms-13** (unanswerable)

Q: What observed limit does this analysis set for an A mass of 30 GeV?

A: Not answerable: the analysis covers 1 to 15 GeV only.

## DarkSide: liquid argon ionization model

**ds-01** (factual, PDF page 2)

Q: What kind of detector do the DarkSide experiments use, and which two signals does it record?

A: Dual-phase liquid argon time projection chambers, recording primary scintillation (S1) and ionization (S2).

**ds-02** (conceptual, PDF page 2)

Q: What is the ionization yield, and why does it matter for light dark matter?

A: The number of ionization electrons produced per unit of recoil energy. Interpreting low-mass WIMP data depends critically on modelling it accurately.

**ds-03** (numeric, PDF page 2)

Q: How big was DarkSide-50 and when did it run?

A: 46 kg active mass of underground argon, operating between 2012 and 2019.

**ds-04** (factual, PDF page 1, 3)

Q: Which datasets go into the new global fit of the argon response?

A: DarkSide-50 (AmC data), ARIS, SCENE and the new ReD measurements.

**ds-05** (conceptual, PDF page 3)

Q: Why are the ReD measurements so informative?

A: They cover 2 to 10 keV with few-percent uncertainties, where the choice of screening potential has the largest effect on the ionization response.

**ds-06** (comparison, PDF page 1)

Q: Which three screening functions were compared, and which one did the data favour?

A: ZBL, Moliere and Lenz-Jensen; Lenz-Jensen is strongly favoured.

**ds-07** (numeric, PDF page 4)

Q: How strong is the statistical preference for the winning screening model over each alternative?

A: log10 Bayes factor 3.8 over ZBL (nearly 10^4 to 1) and 7.2 over Moliere (more than 10^7 to 1).

**ds-08** (conceptual, PDF page 3)

Q: What problem affected earlier implementations of the Moliere model, and how was it fixed?

A: They used the Winterbon approximation, whose coefficients were reproduced incorrectly in a widely used compilation and which deviates from the true stopping power. The Wilson parametrization is used instead.

**ds-09** (table, PDF page 3)

Q: Which two model parameters are varied in the fit, and what drift field is fixed?

A: C_box and beta are varied; the drift field is fixed at 200 V/cm.

**ds-10** (numeric, PDF page 4, 5)

Q: By how much does the new model improve the DarkSide-50 limit at 1.2 GeV?

A: Up to a factor of 5 with quenching fluctuations (QF) and a factor of 2 to 3 without (NQ).

**ds-11** (numeric, PDF page 5)

Q: What threshold and exposure are assumed for the DarkSide-20k projection?

A: A 2-electron threshold and 342 ton-year exposure.

**ds-12** (unanswerable)

Q: What best-fit values were obtained for C_box and beta?

A: Not answerable: the paper names the parameters but reports no fitted values.

## MPD at NICA: electron identification

**mpd-01** (factual, PDF page 1)

Q: Which experiment and collider does the electron identification study concern?

A: The Multi-Purpose Detector (MPD) at the NICA collider.

**mpd-02** (factual, PDF page 1)

Q: Which detector subsystems make up the central part of MPD?

A: Time Projection Chamber, Time-of-Flight detector and Electromagnetic Calorimeter.

**mpd-03** (conceptual, PDF page 2)

Q: Why is the tracking chamber alone not enough to select electrons?

A: Its energy-loss measurement cannot give a high-purity sample alone; TOF improves purity and the calorimeter adds electron-hadron separation through energy and E/p.

**mpd-04** (numeric, PDF page 3)

Q: What purity and efficiency do the traditional cuts reach with TOF, and then with the calorimeter added?

A: With TOF about 80% purity and 50% efficiency; adding ECal gives near 100% purity at about 40% efficiency.

**mpd-05** (factual, PDF page 3)

Q: What simulated data were used to train the classifiers?

A: Full detector simulation of Bi+Bi collisions at 9.2 GeV from the UrQMD generator within MPDROOT.

**mpd-06** (factual, PDF page 3)

Q: What input variables do the classifiers use?

A: Momentum, TPC hits, dE/dx, beta, E/p, distance of closest approach, vertex chi-square, azimuthal angle and pseudorapidity.

**mpd-07** (comparison, PDF page 4)

Q: What two kinds of classifier are compared, and how do they differ?

A: A multi-layer perceptron (layered neural network) and boosted decision trees (a sequence of trees that focus on earlier mistakes).

**mpd-08** (conceptual, PDF page 5)

Q: Why were separate models trained for different momentum ranges?

A: Momentum-integrated models lose discrimination at high momentum; training per interval lets them adapt to the changing power of each input.

**mpd-09** (conceptual, PDF page 5)

Q: How was overtraining checked, and was any found?

A: With a Kolmogorov-Smirnov test; no significant overtraining was observed.

**mpd-10** (multi-hop, PDF page 7)

Q: Which classifier performs better at high momentum, and what explanation is offered?

A: The MLP is more stable. The classifiers rank inputs differently: the MLP leans on E/p at high momentum, where the calorimeter is effective, while the BDT uses dE/dx in every interval.

**mpd-11** (numeric, PDF page 7)

Q: How much does the neural network improve on the cut-based method, and what could that mean for dielectron measurements?

A: Efficiency improves by about 50% with purity near 100%, which could give about a factor of 2 enhancement in the dielectron signal.

**mpd-12** (unanswerable)

Q: How long did it take to train the neural network?

A: Not answerable: training time is not reported.

## BESIII: Lambda_c+ branching fractions

**bes-01** (factual, PDF page 1)

Q: What does the BESIII paper measure?

A: Absolute branching fractions of twelve hadronic decay modes of the charmed baryon Lambda_c+, plus pair-production cross sections and effective form factors.

**bes-02** (numeric, PDF page 3)

Q: How much data was used and over what range of collision energies?

A: 4.5 fb^-1 of e+e- data between 4599.53 and 4698.82 MeV, at seven energy points.

**bes-03** (conceptual, PDF page 3)

Q: What is the difference between a single tag and a double tag?

A: A single tag reconstructs one Lambda_c in a signal mode with no requirement on the rest of the event; a double tag reconstructs both.

**bes-04** (conceptual, PDF page 8)

Q: Why does the double-tag method reduce some systematic uncertainties?

A: Uncertainties from selecting the single tags largely cancel.

**bes-05** (factual, PDF page 5)

Q: Which variables separate Lambda_c signal from combinatorial background?

A: The beam-constrained mass M_BC and the energy difference Delta E.

**bes-06** (table, PDF page 1, 12)

Q: What is the measured branching fraction of Lambda_c+ to p K- pi+, and how does it compare with the PDG value?

A: (6.61 +/- 0.11 +/- 0.12)% against PDG 2025 (6.35 +/- 0.25)%: consistent within uncertainties and more precise.

**bes-07** (table, PDF page 12)

Q: Which of the twelve modes has the largest branching fraction, and which the smallest?

A: Largest: Lambda pi+ pi0 at 6.67% (just above p K- pi+ at 6.61%). Smallest: p pi+ pi- at 0.499%.

**bes-08** (table, PDF page 13)

Q: What is the Born cross section for pair production at the lowest energy point?

A: 213.1 +/- 3.9 +/- 1.9 pb at 4599.53 MeV.

**bes-09** (table, PDF page 12)

Q: Which energy point has the largest integrated luminosity?

A: 4681.92 MeV, with 1667.4 pb^-1.

**bes-10** (conceptual, PDF page 10)

Q: How are the branching fractions extracted across modes and energies?

A: By a simultaneous global least-squares fit for 12 branching fractions and 7 pair yields, accounting for statistical and systematic correlations.

**bes-11** (multi-hop, PDF page 2)

Q: Why does a precise p K- pi+ branching fraction matter beyond charm physics?

A: It is the dominant systematic in LHCb's measurement of |Vcb/Vub|, and Lambda_c branching fractions dominate uncertainties in studies of excited charm and bottom baryons.

**bes-12** (comparison, PDF page 1, 3)

Q: How much more precise is this work than earlier BESIII results?

A: Precision improves by a factor of 2 to 3, using a sample about eight times larger.

**bes-13** (unanswerable)

Q: What branching fraction does the paper report for the semileptonic decay of Lambda_c+ to Lambda e+ nu?

A: Not answerable: only hadronic modes are measured.

## Cross-document

**x-01** (cross-document)

Q: Which of these papers apply machine learning, and to what task?

A: CMS uses a graph neural network to estimate the mass of merged photon pairs; MPD uses MLP and BDT classifiers to identify electrons.

**x-02** (cross-document)

Q: Compare the magnetic field strengths of the CMS, BESIII and MPD detectors.

A: CMS 3.8 T, BESIII 1.0 T, MPD 0.5 T.

**x-03** (cross-document)

Q: Which papers set or project exclusion limits, and at what confidence level?

A: CMS at 95% CL (H to AA to four photons); DarkSide at 90% CL (WIMP-nucleon interactions).

**x-04** (cross-document)

Q: Which study is about dark matter?

A: The DarkSide liquid argon paper (low-mass WIMPs).

**x-05** (cross-document)

Q: Which analysis used more integrated luminosity, CMS or BESIII?

A: CMS: 138 fb^-1 against 4.5 fb^-1.

**x-06** (cross-document)

Q: What detector technologies do the four studies use to measure photons or electrons?

A: CMS: lead tungstate crystal calorimeter. BESIII: CsI(Tl) calorimeter. MPD: TPC, TOF and electromagnetic calorimeter. DarkSide: liquid argon TPC recording scintillation and ionization.
