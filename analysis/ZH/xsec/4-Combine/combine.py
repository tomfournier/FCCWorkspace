#################################
### STANDARD LIBRARIES IMPORT ###
#################################

import time

t = time.time()



########################
### ARGUMENT PARSING ###
########################

from parsing import set_log
from zh_xsec.parsing import create_parser
from logger import get_logger
arg = create_parser('4-Combine', 'combine').parse_args()
set_log(arg)

LOGGER = get_logger(__name__)



##########################################################
### IMPORT FUNCTIONS AND PARAMETERS FROM CUSTOM MODULE ###
##########################################################

from zh_xsec.userConfig import loc
from constants import Z_DECAYS, H_DECAYS_FIT
from samples import get_process_dict
from tools.utils import timer
from datacard import do_combine



#############################
### SETUP CONFIG SETTINGS ###
#############################

cat, ecm, sels = arg.cat, arg.ecm, arg.sels.split('-')

mc_stats = arg.mc_stats    # Include MC statistical uncertainties (default: False, assume Poisson)
rebin    = arg.rebin       # Histogram rebinning factor (1 = no rebinning)
intLumi  = arg.intLumi     # Luminosity scaling factor for normalization
scales = {}                # Re-scale histograms (value per process)
only_asimov = False        # Apply scales only to asimov histograms

sigs = ['ZH']
bkgs = ['ZZ', 'WW', 'Zgamma', 'Rare'] + (['tt'] if cat=='qq' and ecm==365 else [])

sig_procs = get_process_dict(sigs, ecm, h_decays=H_DECAYS_FIT)
bkg_procs = get_process_dict(bkgs, ecm)

categories = [f'z_{cat}_high', f'z_{cat}_low']
hist_names = ['zqq_m_recoil_m_mva_fit_high_1D', 'zqq_m_recoil_m_mva_fit_low_1D'] if cat=='qq' else \
    ['zll_recoil_m_fit_high', 'zll_recoil_m_fit_low']
hist_names = {
    'ee':   ['zll_recoil_m_fit_high',          'zll_recoil_m_fit_low'],
    'mumu': ['zll_recoil_m_fit_high',          'zll_recoil_m_fit_low'],
    'qq':   ['zqq_m_recoil_m_mva_fit_high_1D', 'zqq_m_recoil_m_mva_fit_low_1D'],
}[cat]

# Define systematic uncertainties
systs, systs_procs = {}, {}
if not arg.only_stat:
    # (1% log-normal normalization, uncorrelated)
    systs.update({f'{proc}_norm': {'type': 'lnN', 'value': 1.01, 'procs': [proc]} for proc in bkg_procs.keys()})

if  not arg.no_systs and not arg.only_stat:
    lep = 'SCALE_EL' if cat=='ee' else ('SCALE_MU' if cat=='mumu' else 'SCALE_JET')
    systs.update({s: {'type': 'shape', 'value': 1,  'procs': sigs} for s in ['sqrts', lep, 'BES']})
    
    # Shape systematics for the leptonic channels: sqrt(s), lepton scale and BES
    systs_procs = {s: {'*':{'processes': sig_procs}, 'procs': sigs} for s in ['sqrts', lep]}
    systs_procs.update({
        'BES': {'Up':   {'processes':[f'wzp6_ee_{x}H_BES-higher-1pc_ecm{ecm}' for x in Z_DECAYS], 'procs':sigs},
                'Down': {'processes':[f'wzp6_ee_{x}H_BES-lower-1pc_ecm{ecm}'  for x in Z_DECAYS], 'procs':sigs}}
    })



##########################
### EXECUTION FUNCTION ###
##########################

def main() -> None:
    for sel in sels:
        inputDir  = loc.get('HIST_PROC', cat, ecm, sel)
        outputDir = loc.get('FIT_CARD',  cat, ecm, sel)

        do_combine(inputDir, outputDir, hist_names, categories, sig_procs, bkg_procs, systs,
                   systs_procs, rebin, intLumi, scales, only_asimov, mc_stats)
    return None



######################
### CODE EXECUTION ###
######################

if __name__=='__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass  # Do not show Traceback when doing keyboard interrupt
    except Exception:
        LOGGER.error('Error occured during execution', exc_info=True)
    finally:
        # Print execution time
        timer(t)
