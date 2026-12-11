#################################
### STANDARD LIBRARIES IMPORT ###
#################################

from time import time

# Start timer for performance tracking
t = time()



########################
### ARGUMENT PARSING ###
########################

from constants import Z_DECAYS
from parsing import set_log
from zh_xsec.parsing import create_parser
from logger import INSPECT, get_logger
from tools.utils import timer
parser = create_parser('4-Combine', 'process_histogram')
arg = parser.parse_args()
set_log(arg)

LOGGER = get_logger(__name__)



##########################################################
### IMPORT FUNCTIONS AND PARAMETERS FROM CUSTOM MODULE ###
##########################################################

# Load directory paths and histogram processing utilities
from zh_xsec.userConfig import loc
loc.set_default_type('Path')
from samples import H_DECAYS_ALL, get_process_dict, get_process_list
from zh_xsec.sel.presel.leptonic import get_systs_list
from tools.process import get_hist, concat, unroll



#############################
### SETUP CONFIG SETTINGS ###
#############################

# Decay categories to process (from command-line: cat1-cat2 format)
cat, ecm, sels = arg.cat, arg.ecm, arg.sels.split('-')

inputdir = loc.get('HIST_RAW', cat, ecm)

samples = list(get_process_list(cat, ecm).keys())
hNames = ['zll_recoil_m', 'zll_recoil_m_tot'] if cat in ['ee', 'mumu'] else ['zqq_recoil_m', 'zqq_recoil_m_tot', 'zqq_m_recoil_m_mva', 'zqq_m_recoil_m_old_mva']

# √s and Leptons-scale Variation
hNames += get_systs_list(cat) if cat in ['ee', 'mumu'] else []
# Adding BES Samples



# Define cross-section scaling factors based on polarization or luminosity
# Used to rescale histograms to match different beam configurations
if arg.ILC:        # ILC configuration
    scales = {'ZH': 1.048, 'WW': 0.971, 'ZZ': 0.939, 'Zgamma': 0.919}
elif arg.polL:     # Left-handed polarization
    scales = {'ZH': 1.554, 'WW': 2.166, 'ZZ': 1.330, 'Zgamma': 1.263}
elif arg.polR:     # Right-handed polarization
    scales = {'ZH': 1.047, 'WW': 0.219, 'ZZ': 1.011, 'Zgamma': 1.018}
else:              # No scaling
    scales = {}

processes   = get_process_dict(None, ecm, H_decays=H_DECAYS_ALL)
proc_scales = {sample:scale for process, scale in scales.items() for sample in processes.get(process, ())}
if proc_scales!={}:
    LOGGER.info('Rescaling histograms to alternative cross-sections')



########################
### HELPER FUNCTIONS ###
########################

def process_hist(hName: str, hists: list, proc: str, sel: str) -> list:
    high, low = ('_high', '_low') if 'mva' in hName else ('', '')
    suffix_high, suffix_low = f'_{sel}_high_histo', f'_{sel}_low_histo'

    # Retrieve high and low region histograms with optional scaling
    h_high = get_hist(hName+high, proc, inputdir, suffix_high, 1, proc_scales)
    h_low  = get_hist(hName+low,  proc, inputdir, suffix_low,  1, proc_scales)

    if h_high is None or h_low is None:
        return hists

    base = 'zll_recoil_m'  # TODO: Adapt it to the hadronic channel and general histo names
    sfx = hName.removeprefix(base) or \
        ('_BESUp' if 'higher' in proc else ('_BESDown' if 'lower' in proc else ''))

    h_high.SetName(f'{base}_fit_high{sfx}')
    h_low.SetName(f'{base}_fit_low{sfx}')

    class_name, h_list = h_high.ClassName(), []
    if 'TH1' in class_name:
        h = concat([h_low, h_high], hName, f'{base}_fit{sfx}')
        h_list.extend([h, h_high, h_low])
    elif 'TH2' in class_name or 'TH3' in class_name:
        h_high_1D = unroll(h_high, f'{base}_fit_high_1D{sfx}')
        h_low_1D  = unroll(h_low,  f'{base}_fit_low_1D{sfx}')
        h_list.extend([h_high, h_low, h_high_1D, h_low_1D])

    return hists.extend(h_list)


def write_hists(fOut, hists):
    hist_names = [h.GetName() for h in hists]
    LOGGER.log(INSPECT, 'Saving: \n\t'+'\n\t'.join(hist_names))
    
    import ROOT
    f = ROOT.TFile(str(fOut), 'RECREATE')
    for hist in hists: hist.Write()
    f.Close()
    LOGGER.info(f'Saved histograms in {fOut}')

    return None



##########################
### EXECUTION FUNCTION ###
##########################

def main() -> None:
    """Process measurement histograms: split by BDT score and combine channels.

    For each selection, this function:
    1. Loads preprocessed histograms from measurement stage
    2. Splits histograms into high/low BDT score control regions (signal vs background enriched)
    3. Combines channels and applies cross-section scaling
    4. Saves processed histograms for combine/fit stages

    Returns:
        None (writes processed histograms to HIST_PROC directories)
    """

    # Process each selection strategy
    for sel in sels:
        LOGGER.info(f'Processing histograms for {sel}')

        outputDir = loc.get('HIST_PROC', cat, ecm, sel)
        outputDir.mkdir(exist_ok=True, parents=True)

        # Filter samples to only those that exist for this selection
        existing_samples = [s for s in samples if (inputdir / f'{s}_{sel}_histo.root').exists()]
        if not existing_samples:
            LOGGER.warning(f'No sample found for {sel} in {cat}')
            continue

        # Process each sample
        for sample in existing_samples:
            LOGGER.debug(f'Processing {sample}')
            hists, has_valid_hist = [], False
            for hName in hNames:
                process_hist(hName, hists, sample, sel)
                has_valid_hist = True

            # Skip sample if no valid histograms found
            if not has_valid_hist:
                LOGGER.warning(f'No valid histogram found for {sample}, skipping file creation')
                continue

            # Write histograms to ROOT file
            fOut = outputDir / f'{sample}.root'
            write_hists(fOut, hists)

    return None



######################
### CODE EXECUTION ###
######################

if __name__=='__main__':
    try:
        # Run histogram processing pipeline
        main()
    except KeyboardInterrupt:
        pass  # Do not show Traceback when doing keyboard interrupt
    except Exception:
        LOGGER.error('Error occured during execution', exc_info=True)
    finally:
        # Print execution time
        timer(t)
