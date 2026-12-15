from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import ROOT

from .helper import setup_alias, cutflow



########################
### HELPER FUNCTIONS ###
########################

def veto_leptonic(
        df: 'ROOT.ROOT.RDataFrame',
        cat: str,
        ecm: int
) -> 'ROOT.ROOT.RDataFrame':

    if cat == 'mumu': df = df.Define(f'leps_{cat}', 'FCCAnalyses::ReconstructedParticle::sel_p(20)(muons_all)')
    elif cat == 'ee': df = df.Define(f'leps_{cat}', 'FCCAnalyses::ReconstructedParticle::sel_p(20)(electrons_all)')
    else: raise ValueError(f'cat = {cat} not supported')

    df = df.Define(f'leps_{cat}_q',       f'FCCAnalyses::ReconstructedParticle::get_charge(leps_{cat})')
    df = df.Define(f'leps_{cat}_no',      f'FCCAnalyses::ReconstructedParticle::get_n(leps_{cat})')
    df = df.Define(f'leps_{cat}_iso',     f'FCCAnalyses::coneIsolation(0.01, 0.5)(leps_{cat}, ReconstructedParticles)')
    df = df.Define(f'leps_{cat}_sel_iso', f'FCCAnalyses::sel_isol(0.25)(leps_{cat}, leps_{cat}_iso)')  # 0.25

    # Do not veto the H-ll candidates, it suppresses HZZ
    # Tighter selection in leptonic channel, can safely remove this here
    df = df.Define(f'zbuilder_result_H{cat}', f'FCCAnalyses::resonanceBuilder_mass_recoil(125, 91.2, 0.4, {ecm}, false)'
                   f'(leps_{cat}, MCRecoAssociations0, MCRecoAssociations1, ReconstructedParticles, Particle, Particle0, Particle1)')
    df = df.Define(f'zll_H{cat}',             f'ROOT::VecOps::RVec<edm4hep::ReconstructedParticleData>{{zbuilder_result_H{cat}[0]}}')  # the Z
    df = df.Define(f'zll_H{cat}_m',           f'FCCAnalyses::ReconstructedParticle::get_mass(zll_H{cat})[0]')
    df = df.Define(f'zll_leps_H{cat}',        f'ROOT::VecOps::RVec<edm4hep::ReconstructedParticleData>{{zbuilder_result_H{cat}[1],zbuilder_result_H{cat}[2]}}')  # the leptons
    df = df.Define(f'zll_leps_dummy_{cat}',    'ROOT::VecOps::RVec<edm4hep::ReconstructedParticleData>{{}}')  # the leptons
    df = df.Define(f'leps_to_remove_{cat}',   f'return (zll_H{cat}_m > (125-3) && zll_H{cat}_m < (125+3)) ? zll_leps_H{cat} : zll_leps_dummy_{cat}')
    df = df.Define(f'leps_good_{cat}',        f'FCCAnalyses::ReconstructedParticle::remove(leps_{cat}, leps_to_remove_{cat})')

    df = df.Define(f'zbuilder_result_{cat}', f'FCCAnalyses::resonanceBuilder_mass_recoil(91.2, 125, 0.4, {ecm}, false)'
                   f'(leps_{cat}, MCRecoAssociations0, MCRecoAssociations1, ReconstructedParticles, Particle, Particle0, Particle1)')
    df = df.Define(f'zll_{cat}',             f'ROOT::VecOps::RVec<edm4hep::ReconstructedParticleData>{{zbuilder_result_{cat}[0]}}')  # the Z
    df = df.Define(f'zll_leps_{cat}',        f'ROOT::VecOps::RVec<edm4hep::ReconstructedParticleData>{{zbuilder_result_{cat}[1],zbuilder_result_{cat}[2]}}')  # the leptons
    df = df.Define(f'zll_m_{cat}',           f'FCCAnalyses::ReconstructedParticle::get_mass(zll_{cat})[0]')
    df = df.Define(f'zll_p_{cat}',           f'FCCAnalyses::ReconstructedParticle::get_p(zll_{cat})[0]')
    df = df.Define(f'zll_recoil_{cat}',      f'FCCAnalyses::ReconstructedParticle::recoilBuilder({ecm})(zll_{cat})')
    df = df.Define(f'zll_recoil_m_{cat}',    f'FCCAnalyses::ReconstructedParticle::get_mass(zll_recoil_{cat})[0]')

    sel_leps = f'leps_{cat}_no >= 2 && leps_{cat}_sel_iso.size() > 0 && abs(Sum(leps_{cat}_q)) < leps_{cat}_q.size()'
    sel_mll  = f'zll_m_{cat} > 86 && zll_m_{cat} < 96'
    if   ecm == 240: sel_pll = f'zll_p_{cat} > 20 && zll_p_{cat} < 70'
    elif ecm == 365: sel_pll = f'zll_p_{cat} > 50 && zll_p_{cat} < 150'
    else: raise ValueError(f'ecm = {ecm} is not supported, choose between [240, 365]')
    sel_recoil = f'zll_recoil_m_{cat} > 100 && zll_recoil_m_{cat} < 150'

    df = df.Filter(f'!({sel_leps} && {sel_mll} && {sel_pll} && {sel_recoil})')
    return df


def make_pseudojets(
        df: 'ROOT.ROOT.RDataFrame',
        ecm: int
) -> 'ROOT.ROOT.RDataFrame':

    # Remove isolated photons and leptons from clustering
    # Ensure orthogonality with leptonic channel
    df = df.Define('muons_all_p',     'FCCAnalyses::ReconstructedParticle::get_p(muons_all)')
    df = df.Define('photons_all_p',   'FCCAnalyses::ReconstructedParticle::get_p(photons_all)')
    df = df.Define('electrons_all_p', 'FCCAnalyses::ReconstructedParticle::get_p(electrons_all)')
    if ecm == 240:
        df = df.Define('muons',     'FCCAnalyses::sel_range(40, 95, false)(muons_all, muons_all_p)')
        df = df.Define('photons',   'FCCAnalyses::sel_range(40, 95, false)(photons_all, photons_all_p)')
        df = df.Define('electrons', 'FCCAnalyses::sel_range(40, 95, false)(electrons_all, electrons_all_p)')
    elif ecm == 365:
        df = df.Define('muons',     'FCCAnalyses::sel_range(20, 170, false)(muons_all, muons_all_p)')
        df = df.Define('photons',   'FCCAnalyses::sel_range(20, 170, false)(photons_all, photons_all_p)')
        df = df.Define('electrons', 'FCCAnalyses::sel_range(20, 170, false)(electrons_all, electrons_all_p)')
    else:
        raise ValueError(f'{ecm = } not supported, choose between [240, 365]')

    df = df.Define('rps_no_photons',                 'FCCAnalyses::ReconstructedParticle::remove(ReconstructedParticles, photons)')
    df = df.Define('rps_no_photons_muons',           'FCCAnalyses::ReconstructedParticle::remove(rps_no_photons, muons)')
    df = df.Define('rps_no_photons_muons_electrons', 'FCCAnalyses::ReconstructedParticle::remove(rps_no_photons_muons, electrons)')
    df = df.Alias('rps_sel', 'rps_no_photons_muons_electrons')

    # Define PF candidates collection by removing the muons, electrons and photons
    df = df.Define('RP_px', 'FCCAnalyses::ReconstructedParticle::get_px(rps_sel)')
    df = df.Define('RP_py', 'FCCAnalyses::ReconstructedParticle::get_py(rps_sel)')
    df = df.Define('RP_pz', 'FCCAnalyses::ReconstructedParticle::get_pz(rps_sel)')
    df = df.Define('RP_e',  'FCCAnalyses::ReconstructedParticle::get_e(rps_sel)')
    df = df.Define('RP_q',  'FCCAnalyses::ReconstructedParticle::get_charge(rps_sel)')
    df = df.Define('pseudo_jets', 'FCCAnalyses::JetClusteringUtils::set_pseudoJets(RP_px, RP_py, RP_pz, RP_e)')

    return df


def get_jets(df, njets: int):
    if njets==0:  # inclusive
        df = df.Define('clustered_jets_N0', 'JetClustering::clustering_kt(0.6, 0, 5, 1, 0)(pseudo_jets)')
    else:
        df = df.Define(f'clustered_jets_N{njets}', f'JetClustering::clustering_ee_kt(2, {njets}, 0, 10)(pseudo_jets)')
    df = df.Define(f'jets_N{njets}',    f'FCCAnalyses::JetClusteringUtils::get_pseudoJets(clustered_jets_N{njets})')

    # Used in the SCALE_JET systematics definition
    df = df.Define(f'jets_px_N{njets}', f'FCCAnalyses::JetClusteringUtils::get_px(jets_N{njets})')
    df = df.Define(f'jets_py_N{njets}', f'FCCAnalyses::JetClusteringUtils::get_py(jets_N{njets})')
    df = df.Define(f'jets_pz_N{njets}', f'FCCAnalyses::JetClusteringUtils::get_pz(jets_N{njets})')
    df = df.Define(f'jets_e_N{njets}',  f'FCCAnalyses::JetClusteringUtils::get_e(jets_N{njets})')
    df = df.Define(f'jets_m_N{njets}',  f'FCCAnalyses::JetClusteringUtils::get_m(jets_N{njets})')

    df = df.Define(f'jets_rp_N{njets}', f'FCCAnalyses::jets2rp(jets_N{njets})')

    return df


def recoil_builder(
        df: 'ROOT.ROOT.RDataFrame',
        ecm: int,
        njets: int,
        tag: str = ''
) -> 'ROOT.ROOT.RDataFrame':

    df = df.Define(f'jets_rp_cand_N{njets}{tag}', f'FCCAnalyses::select_jets(jets_rp_N{njets}{tag})')  # reduces potentially the jet multiplicity
    df = df.Define(f'njets_cand_N{njets}{tag}',   f'jets_rp_cand_N{njets}{tag}.size()')

    df = df.Define(f'zbuilder_N{njets}{tag}',     f'FCCAnalyses::resonanceBuilder_mass_recoil_hadronic(91.2, 125, {ecm})(jets_rp_cand_N{njets}{tag})')
    df = df.Define(f'zqq_N{njets}{tag}',          f'Vec_rp {{zbuilder_N{njets}{tag}[0]}}')  # the Z
    df = df.Define(f'zqq_jets_N{njets}{tag}',     f'Vec_rp {{zbuilder_N{njets}{tag}[1],zbuilder_N{njets}{tag}[2]}}')  # the jets
    df = df.Define(f'zqq_m_N{njets}{tag}',        f'FCCAnalyses::ReconstructedParticle::get_mass(zqq_N{njets}{tag})[0]')
    df = df.Define(f'zqq_p_N{njets}{tag}',        f'FCCAnalyses::ReconstructedParticle::get_p(zqq_N{njets}{tag})[0]')
    df = df.Define(f'zqq_recoil_N{njets}{tag}',   f'FCCAnalyses::ReconstructedParticle::recoilBuilder({ecm})(zqq_N{njets}{tag})')
    df = df.Define(f'zqq_recoil_m_N{njets}{tag}', f'FCCAnalyses::ReconstructedParticle::get_mass(zqq_recoil_N{njets}{tag})[0]')

    return df


def compare_algo(
        df: 'ROOT.ROOT.RDataFrame',
        hists: list['ROOT.TH1', 'ROOT.TParameter'],
        ecm: int,
        jan: bool = False,
        tag: str = ''
) -> tuple['ROOT.ROOT.RDataFrame', list['ROOT.TH1', 'ROOT.TParameter']]:

    df = df.Define(f'zqq_algo{tag}', f'std::vector<Vec_rp> r = {{zqq_N0{tag}, zqq_N2{tag}, zqq_N4{tag}, zqq_N6{tag}}}; return r;')
    if jan:
        df = df.Define(f'zqq_algo_jets{tag}', f'std::vector<Vec_rp> r = {{jets_rp_cand_N0{tag}, jets_rp_cand_N2{tag}, jets_rp_cand_N4{tag}, jets_rp_cand_N6{tag}}}; return r;')
    else:
        df = df.Define(f'zqq_algo_jets{tag}', f'std::vector<Vec_rp> r = {{zqq_jets_N0{tag}, zqq_jets_N2{tag}, zqq_jets_N4{tag}, zqq_jets_N6{tag}}}; return r;')
    df = df.Define(f'zqq_algo_m{tag}',        f'Vec_f r = {{zqq_m_N0{tag}, zqq_m_N2{tag}, zqq_m_N4{tag}, zqq_m_N6{tag}}}; return r;')
    df = df.Define(f'zqq_algo_p{tag}',        f'Vec_f r = {{zqq_p_N0{tag}, zqq_p_N2{tag}, zqq_p_N4{tag}, zqq_p_N6{tag}}}; return r;')
    df = df.Define(f'zqq_algo_recoil_m{tag}', f'Vec_f r = {{zqq_recoil_m_N0{tag}, zqq_recoil_m_N2{tag}, zqq_recoil_m_N4{tag}, zqq_recoil_m_N6{tag}}}; return r;')
    df = df.Define(f'njets_algo{tag}',        f'Vec_i r = {{(int)njets_cand_N0{tag}, (int)njets_cand_N2{tag}, (int)njets_cand_N4{tag}, (int)njets_cand_N6{tag}}}; return r;')
    df = df.Define(f'njets_algo_target{tag}',  'Vec_i r = {0, 2, 4, 6}; return r;')
    df = df.Define(f'best_idx{tag}',          f'FCCAnalyses::best_clustering_idx(zqq_algo_m{tag}, zqq_algo_p{tag}, zqq_algo_recoil_m{tag}, njets_algo{tag}, njets_algo_target{tag}, {ecm})')

    hists.append(df.Histo1D((f'best_cluster_idx{tag}', '', *(15, -5, 10)), f'best_idx{tag}'))

    # njets for inclusive clustering
    hists.append(df.Histo1D((f'njets_incl{tag}', '', *(50, 0, 50)), f'njets_cand_N0{tag}'))
    df_incl = df.Filter(f'best_idx{tag} == 0')
    hists.append(df_incl.Histo1D((f'njets_inclusive{tag}', '', *(50, 0, 50)), f'njets_cand_N0{tag}'))

    return df, hists


def best_algo_variables(df: 'ROOT.ROOT.RDataFrame') -> 'ROOT.ROOT.RDataFrame':

    df = df.Define('zqq',          'zqq_algo[best_idx]')
    df = df.Define('zqq_m',        'zqq_algo_m[best_idx]')
    df = df.Define('zqq_p',        'zqq_algo_p[best_idx]')
    df = df.Define('zqq_e',        'FCCAnalyses::ReconstructedParticle::get_e(zqq)[0]')
    df = df.Define('zqq_pT',       'FCCAnalyses::ReconstructedParticle::get_pt(zqq)[0]')
    df = df.Define('zqq_theta',    'FCCAnalyses::ReconstructedParticle::get_theta(zqq)[0]')
    df = df.Define('zqq_costheta', 'FCCAnalyses::get_costheta(zqq)[0]')
    df = df.Define('zqq_recoil_m', 'zqq_algo_recoil_m[best_idx]')

    df = df.Define('zqq_jets',          'zqq_algo_jets[best_idx]')
    df = df.Define('zqq_jets_e',        'FCCAnalyses::ReconstructedParticle::get_e(zqq_jets)')
    df = df.Define('zqq_jets_p',        'FCCAnalyses::ReconstructedParticle::get_p(zqq_jets)')
    df = df.Define('zqq_jets_pT',       'FCCAnalyses::ReconstructedParticle::get_pt(zqq_jets)')
    df = df.Define('zqq_jets_theta',    'FCCAnalyses::ReconstructedParticle::get_theta(zqq_jets)')
    df = df.Define('zqq_jets_costheta', 'FCCAnalyses::get_costheta(zqq_jets)')

    df = df.Define('njets', 'njets_algo[best_idx]')

    return df


def jets_kinematics(df: 'ROOT.ROOT.RDataFrame') -> 'ROOT.ROOT.RDataFrame':

    # Jet kinematics
    df = df.Define('leading_idx',    '(zqq_jets_p[0] > zqq_jets_p[1]) ? 0 : 1')
    df = df.Define('subleading_idx', '(zqq_jets_p[0] > zqq_jets_p[1]) ? 1 : 0')

    # Leading jet variables
    df = df.Define('leading_e',        'zqq_jets_e[leading_idx]')
    df = df.Define('leading_p',        'zqq_jets_p[leading_idx]')
    df = df.Define('leading_pT',       'zqq_jets_pT[leading_idx]')
    df = df.Define('leading_theta',    'zqq_jets_theta[leading_idx]')
    df = df.Define('leading_costheta', 'zqq_jets_costheta[leading_idx]')

    # Subleading jet variable
    df = df.Define('subleading_e',        'zqq_jets_e[subleading_idx]')
    df = df.Define('subleading_p',        'zqq_jets_p[subleading_idx]')
    df = df.Define('subleading_pT',       'zqq_jets_pT[subleading_idx]')
    df = df.Define('subleading_theta',    'zqq_jets_theta[subleading_idx]')
    df = df.Define('subleading_costheta', 'zqq_jets_costheta[subleading_idx]')

    return df


def W_reconstruction(df: 'ROOT.ROOT.RDataFrame') -> 'ROOT.ROOT.RDataFrame':

    # Attempt to reconstruct WW with 4 jets
    df = df.Define('pairs_WW_N4', 'FCCAnalyses::pair_WW_N4(jets_rp_cand_N4, 78)')
    df = df.Define('W1',          'pairs_WW_N4[0]')
    df = df.Define('W2',          'pairs_WW_N4[1]')
    df = df.Define('W1_m',        'W1.M()')
    df = df.Define('W2_m',        'W2.M()')
    df = df.Define('W1_p',        'W1.P()')
    df = df.Define('W2_p',        'W2.P()')
    df = df.Define('W1_theta',    'W1.Theta()')
    df = df.Define('W2_theta',    'W2.Theta()')
    df = df.Define('W1_costheta', 'std::cos(W1_theta)')
    df = df.Define('W2_costheta', 'std::cos(W2_theta)')
    df = df.Define('delta_mWW4',  'FCCAnalyses::delta_mVV(W1_m, W2_m, 78)')
    df = df.Define('delta_mWW',   'FCCAnalyses::delta_mVV(zqq_m, zqq_recoil_m, 78)')

    return df


def additional_variable(
        df: 'ROOT.ROOT.RDataFrame',
        ecm: int
) -> 'ROOT.ROOT.RDataFrame':

    df = df.Define('acolinearity', 'FCCAnalyses::acolinearity(zqq_jets)')
    df = df.Define('acoplanarity', 'FCCAnalyses::acoplanarity(zqq_jets)')
    df = df.Define('acopolarity',  'FCCAnalyses::acopolarity(zqq_jets)')
    df = df.Define('deltaR',       'FCCAnalyses::deltaR(zqq_jets)')

    df = df.Define('H', 'FCCAnalyses::Higgsstrahlungness(zqq_m, zqq_recoil_m)')

    df = df.Define('visibleEnergy',     'FCCAnalyses::visibleEnergy(ReconstructedParticles, zqq_jets)')
    df = df.Define('missingEnergy_rp', f'FCCAnalyses::missingEnergy({ecm}, ReconstructedParticles)')
    df = df.Define('missingEnergy',     'missingEnergy_rp[0].energy')
    df = df.Define('cosTheta_miss',     'FCCAnalyses::get_cosTheta_miss(missingEnergy_rp)')
    df = df.Define('missingMass',      f'FCCAnalyses::missingMass({ecm}, ReconstructedParticles)')

    # Thrust
    df = df.Define('rps_charged_idx', 'RP_q != 0')  # select only charged particles
    df = df.Define('rps_charged',     'ReconstructedParticles[rps_charged_idx]')
    df = df.Define('rps_charged_p',   'FCCAnalyses::ReconstructedParticle::get_p(rps_charged)')
    df = df.Define('rps_charged_n',   'FCCAnalyses::ReconstructedParticle::get_n(rps_charged)')
    df = df.Define('RP_px_q', 'RP_px[rps_charged_idx]')
    df = df.Define('RP_py_q', 'RP_py[rps_charged_idx]')
    df = df.Define('RP_pz_q', 'RP_pz[rps_charged_idx]')

    df = df.Define('thrust_vec',      'FCCAnalyses::Algorithms::calculate_thrust()(RP_px, RP_py, RP_pz)')
    df = df.Define('thrust',          'thrust_vec[0]')
    df = df.Define('thrust_costheta', 'abs(thrust_vec[3])')

    return df


def define_systs(
        df: 'ROOT.RDataFrame',
        hists: list['ROOT.RDataFrame', 'ROOT.TParameter'],
        ecm: int,
        jan: bool = False
) -> tuple['ROOT.RDataFrame', list['ROOT.RDataFrame', 'ROOT.TParameter']]:

    # sqrt(s) uncertainty
    df = df.Define(f'zqq_recoil_sqrtsUp', f'FCCAnalyses::ReconstructedParticle::recoilBuilder({ecm} + 0.002)(zqq)')
    df = df.Define(f'zqq_recoil_sqrtsDw', f'FCCAnalyses::ReconstructedParticle::recoilBuilder({ecm} - 0.002)(zqq)')

    df = df.Define('zqq_m_sqrtsUp',   'Vec_f r = {zqq_m}; return r[0]')
    df = df.Define('zqq_m_sqrtsDown', 'Vec_f r = {zqq_m}; return r[0]')

    df = df.Define('zqq_recoil_m_sqrtsUp',   'FCCAnalyses::ReconstructedParticle::get_mass(zqq_recoil_sqrtsUp)[0]')
    df = df.Define('zqq_recoil_m_sqrtsDown', 'FCCAnalyses::ReconstructedParticle::get_mass(zqq_recoil_sqrtsDw)[0]')

    # Jet energy scale (JES) and Jet energy resolution (JER)
    for njets in [0, 2, 4, 6]:
        df = df.Define(f'jets_rp_N{njets}_scaleUp', f'FCCAnalyses::jets2rp_smeared(jets_px_N{njets}, jets_py_N{njets}, jets_pz_N{njets}, jets_e_N{njets}, jets_m_N{njets}, 1.01, 0.04, 1.01, rdfentry_)')
        df = df.Define(f'jets_rp_N{njets}_scaleDw', f'FCCAnalyses::jets2rp_smeared(jets_px_N{njets}, jets_py_N{njets}, jets_pz_N{njets}, jets_e_N{njets}, jets_m_N{njets}, 0.99, 0.04, 1.01, rdfentry_)')

        df = recoil_builder(df, ecm, njets, '_scaleUp')
        df = recoil_builder(df, ecm, njets, '_scaleDw')

    df, hists = compare_algo(df, hists, ecm, jan, '_scaleUp')
    df, hists = compare_algo(df, hists, ecm, jan, '_scaleDw')

    df = df.Define('zqq_m_SCALE_JETUp',   'zqq_algo_m_scaleUp[best_idx_scaleUp]')
    df = df.Define('zqq_m_SCALE_JETDown', 'zqq_algo_m_scaleDw[best_idx_scaleDw]')

    df = df.Define('zqq_recoil_m_SCALE_JETUp',   'zqq_algo_recoil_m_scaleUp[best_idx_scaleUp]')
    df = df.Define('zqq_recoil_m_SCALE_JETDown', 'zqq_algo_recoil_m_scaleDw[best_idx_scaleDw]')

    return df, hists



######################
### MAIN FUNCTIONS ###
######################

def training_qq(
        df: 'ROOT.ROOT.RDataFrame',
        cat: str,
        ecm: int,
        test: bool = False,
        jan: bool = False
) -> 'ROOT.ROOT.RDataFrame':

    df = setup_alias(df, cat)

    df = df.Define('muons_all',     'FCCAnalyses::ReconstructedParticle::get(Muon0,     ReconstructedParticles)')
    df = df.Define('photons_all',   'FCCAnalyses::ReconstructedParticle::get(Photon0,   ReconstructedParticles)')
    df = df.Define('electrons_all', 'FCCAnalyses::ReconstructedParticle::get(Electron0, ReconstructedParticles)')

    ##########
    ### CUT 0: all events
    ##########

    ##########
    ### CUT 1: Veto w.r.t leptonic channel to ensure orthogonality
    ##########
    df = veto_leptonic(df, 'mumu', ecm)
    df = veto_leptonic(df, 'ee',   ecm)


    df = make_pseudojets(df, ecm)

    # Perform possible clusterings
    for i in [0, 2, 4, 6]:
        df = get_jets(df, i)
        df = recoil_builder(df, ecm, i)

    df, _ = compare_algo(df, [], ecm, jan)

    ##########
    ### CUT 2: remove events failing clustering
    ##########
    df = df.Filter('best_idx >= 0')

    df = best_algo_variables(df)
    df = jets_kinematics(df)
    df = W_reconstruction(df)
    df = additional_variable(df, ecm)



    ###########################
    ### KINEMATIC SELECTION ###
    ###########################

    ##########
    ### CUT 3: Z mass window
    ##########
    if test:
        if   ecm == 240: df = df.Filter('zqq_m > 20 && zqq_m < 140')  # loose
        elif ecm == 365: df = df.Filter('zqq_m > 60 && zqq_m < 200')  # loose
        else: raise ValueError(f'{ecm = } is not supported, choose between [240, 365]')

    ##########
    ### CUT 4: Z momentum (CoM dependent)
    ##########
    if test:
        if   ecm == 240: df = df.Filter('zqq_p > 20 && zqq_p < 90')
        elif ecm == 365: df = df.Filter('zqq_p > 20 && zqq_p < 160')
        else: raise ValueError(f'{ecm = } is not supported, choose between [240, 365]')

    ##########
    ### CUT 5: Z Polar angle
    ##########
    # if test:
    #     df = df.Filter('zqq_costheta > -0.85 && zqq_costheta < 0.85')

    ##########
    ### CUT 6: WW pair removal
    ##########
    # if test:
    #     df = df.Filter('delta_mWW > 6')

    ##########
    ### CUT 7: Polar angle of the missing energy
    ##########
    # if test:
    #     df = df.Filter('cosTheta_miss < 0.995')

    ##########
    ### CUT 8: Thrust (365 GeV)
    ##########
    # if test:
    #     if ecm == 365: df = df.Filter('thrust < 0.85')

    return df


def presel_qq(
        df: 'ROOT.ROOT.RDataFrame',
        cat: str,
        ecm: int,
        dataset: str,
        test: bool = False,
        jan: bool = False
) -> tuple['ROOT.ROOT.RDataFrame', list['ROOT.TH1', 'ROOT.TParameter']]:
    import ROOT

    hists = []
    df = setup_alias(df, cat)

    is_WW_events = 'p8_ee_WW_ecm' in dataset
    if is_WW_events:  # remove muons/electrons from inclusive WW
        df = df.Define('ww_leptonic', 'FCCAnalyses::is_ww_leptonic(Particle, Particle1)')
        df = df.Filter('!ww_leptonic')
    hists.append(ROOT.TParameter(bool)('ww_leptonic_filter', is_WW_events))

    df = df.Define('muons_all',     'FCCAnalyses::ReconstructedParticle::get(Muon0,     ReconstructedParticles)')
    df = df.Define('photons_all',   'FCCAnalyses::ReconstructedParticle::get(Photon0,   ReconstructedParticles)')
    df = df.Define('electrons_all', 'FCCAnalyses::ReconstructedParticle::get(Electron0, ReconstructedParticles)')

    ##########
    ### CUT 0: all events
    ##########
    df, hists = cutflow(df, hists, 0)

    ##########
    ### CUT 1: Veto w.r.t leptonic channel to ensure orthogonality
    ##########
    df = veto_leptonic(df, 'mumu', ecm)
    df = veto_leptonic(df, 'ee',   ecm)
    df, hists = cutflow(df, hists, 1)

    df = make_pseudojets(df, ecm)

    # Perform possible clusterings
    for i in [0, 2, 4, 6]:
        df = get_jets(df, i)
        df = recoil_builder(df, ecm, i)

    df, hists = compare_algo(df, hists, ecm, jan)

    ##########
    ### CUT 2: remove events failing clustering
    ##########
    df = df.Filter('best_idx >= 0')
    df, hists = cutflow(df, hists, 2)

    df = best_algo_variables(df)
    df = jets_kinematics(df)
    df = W_reconstruction(df)
    df = additional_variable(df, ecm)
    df, hists = define_systs(df, hists, ecm, jan)



    ###########################
    ### KINEMATIC SELECTION ###
    ###########################

    ##########
    ### CUT 3: Z mass window
    ##########
    if test or jan:
        if   ecm == 240: df = df.Filter('zqq_m > 20 && zqq_m < 140')  # loose
        elif ecm == 365: df = df.Filter('zqq_m > 60 && zqq_m < 200')  # loose
        else: raise ValueError(f'{ecm = } is not supported, choose between [240, 365]')
        df, hists = cutflow(df, hists, 3)

    ##########
    ### CUT 4: Z momentum (CoM dependent)
    ##########
    if test or jan:
        if   ecm == 240: df = df.Filter('zqq_p > 20 && zqq_p < 90')
        elif ecm == 365: df = df.Filter('zqq_p > 20 && zqq_p < 160')
        else: raise ValueError(f'{ecm = } is not supported, choose between [240, 365]')
        df, hists = cutflow(df, hists, 4)

    ##########
    ### CUT 5: Z Polar angle
    ##########
    # if test or jan:
    #     df = df.Filter('zqq_costheta > -0.85 && zqq_costheta < 0.85')
    #     df, hists = cutflow(df, hists, 5)

    ##########
    ### CUT 6: WW pair removal
    ##########
    # if test or jan:
    #     df = df.Filter('delta_mWW > 6')
    #     df, hists = cutflow(df, hists, 7)

    ##########
    ### CUT 7: Polar angle of the missing energy
    ##########
    # if test or jan:
    #     df = df.Filter('cosTheta_miss < 0.995')
    #     df, hists = cutflow(df, hists, 8)

    ##########
    ### CUT 8: Thrust (365 GeV)
    ##########
    # if test or jan:
    #     if ecm == 365:
    #         df = df.Filter('thrust < 0.85')
    #         df, hists = cutflow(df, hists, 9)

    return df, hists



##############################
### BRANCH LIST DEFINITION ###
##############################

branch_list_qq =[
    'leading_p',    'leading_pT',    'leading_costheta',         # Leading jet kinematics
    'subleading_p', 'subleading_pT', 'subleading_costheta',      # Subleading jet kinematics
    'zqq_m', 'zqq_p', 'zqq_pT', 'zqq_costheta',                  # Z boson kinematics
    'zqq_recoil_m',                                              # Recoil mass (Higgs candidate)
    'delta_mWW4',                                                # Distance from W mass (Inclusive and 4 jets clustering)
    'acolinearity', 'acoplanarity', 'acopolarity', 'deltaR',     # Angular correlation variables
    'visibleEnergy',                                             # Visible energy
    'missingEnergy', 'cosTheta_miss', 'missingMass',             # Missing energy variables
    'thrust', 'thrust_costheta',                                 # Thrust variables
    'njets', 'best_idx',                                         # Number of jets and best clustering variable
    'H',                                                         # Higgsstrahlungness
    'W1_m', 'W1_p', 'W1_costheta',                               # W1 variables (4 jets algorithm)
    'W2_m', 'W2_p', 'W2_costheta',                               # W2 variables (4 jets algorithm)
]

def get_systs_list_qq() -> list[str]:
    systs  = [f'zqq_m_{x}{y}'        for x in ['sqrts', 'SCALE_JET'] for y in ['Up', 'Down']]
    systs += [f'zqq_recoil_m_{x}{y}' for x in ['sqrts', 'SCALE_JET'] for y in ['Up', 'Down']]
    # No histogram for BES, dedicated samples for this systematics
    return systs
