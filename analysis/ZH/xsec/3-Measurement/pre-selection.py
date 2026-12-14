################################
### STANDARD LIBRARY IMPORTS ###
################################

import sys, logging

from pathlib import Path



########################
### ARGUMENT PARSING ###
########################

from zh_xsec.parsing import create_parser
parser = create_parser('3-Measurement', 'pre-selection')
cmd_args = globals().get('cmdline_args')
arguments = cmd_args['unknown'] if cmd_args is not None else sys.argv[1:]
arg, _ = parser.parse_known_args(arguments)

LOGGER = logging.getLogger('FCCAnalyses.pre-selection')



###########################################################
### IMPORT FUNCTIONS AND PARAMETERS FROM CUSTOM MODULES ###
###########################################################

from zh_xsec.userConfig import loc
from samples import get_process_list, get_include, get_exclude
from zh_xsec.sel.presel.leptonic import presel_ll, branch_list_ll, get_systs_list_ll
from zh_xsec.sel.presel.hadronic import presel_qq, branch_list_qq, get_systs_list_qq



##############################
### CONFIGURE INPUT/OUTPUT ###
##############################

cat, ecm, test, jan = arg.cat, arg.ecm, arg.do_test, arg.jan
if jan and test:
    raise ValueError('Cannot use --do-test and --jan at the same time. Choose one at a time')
if jan and cat in ['ee', 'mumu']:
    raise ValueError("Cannot use --jan with cat = 'ee', 'mumu'. Use it with cat = 'qq'")
LOGGER.info(f'Running the pre-selection for {cat = } | {ecm = } | {test = } | {jan = }')

# Output directory for analysis events (default is local directory)
if   test: outputDir = loc.get('EVENTS_TEST', cat, ecm)  # Test subset
elif jan:  outputDir = loc.get('EVENTS_JAN',  cat, ecm)  # Jan's samples
else:      outputDir = loc.get('EVENTS',      cat, ecm)  # Full event samples

# Custom C++ analysis functions for particle selection and kinematic calculations
includePaths = ['../../../../functions/functions.h',
                '../../../../functions/functions_hadronic.h']

# Production tag for accessing centrally produced EDM4Hep event samples
# Points to YAML files containing sample statistics from /cvmfs/fcc.cern.ch
prodTag = 'FCCee/winter2023/IDEA/'

# Process dictionary with cross-section and normalization information
# Source: /cvmfs/fcc.cern.ch/FCCDicts
procDict = 'FCCee_procDict_winter2023_IDEA.json'

# HTCondor batch system configuration (disabled by default)
runBatch   = arg.run_batch           # Submit the job to HTCondor
batchQueue = arg.job_flavor          # Queue for batch submission
compGroup = 'group_u_FCC.local_gen'  # Computing account for resource allocation

# To make HTCondor execute userBatchConfig.sh
# This will make HTCondor detect FCCWorkspace/python and custom modules in analysis/**
userBatchConfig = str(Path(__file__).resolve().parents[4] / 'userBatchConfig.sh')

# Parallel processing configuration
nCPUS = 4 if runBatch else 20  # Number of CPUs for parallel processing (-1 uses all available)

if arg.run_batch:
    LOGGER.info(f'Running script on HTCondor with {nCPUS} CPUs and using {batchQueue} job flavor')



################################
### SETUP SAMPLES TO PROCESS ###
################################

# Retrieve all samples for this channel and energy from central configuration
processList = get_process_list(
    cat, ecm, batch=runBatch,
    onlysig=arg.only_sig, onlybkg=arg.only_bkg,
    include=get_include(arg.include),
    exclude=get_exclude(arg.exclude)
)



#####################################################
### RDF ANALYSIS CLASS FOR PRE-SELECTION WORKFLOW ###
#####################################################

class RDFgraph():
    '''RDataFrame analysis class for pre-selection stage.'''

    @staticmethod
    def dataset_name(dataset) -> str:
        '''Recover the process name for direct-file batch jobs.'''
        if dataset: return dataset

        import os, re
        match = re.fullmatch(r'job_(.+)_chunk_\d+', os.path.basename(os.getcwd()))
        return match.group(1) if match else dataset

    # _________________________________________________________________
    # Mandatory: analysers function to define the analysers to process
    def analysers(df, dataset: str):
        """Apply analysis cuts and compute kinematic variables for the dataframe.

        Args:
            df: Input RDataFrame from EDM4Hep events
            dataset: Name of the sample used

        Returns:
            df: Modified RDataFrame with new kinematic variables and applied selections
            params: A list of histograms, TParameter or other object writable in a root file
        """
        dataset = RDFgraph.dataset_name(dataset)
        if cat in ['ee', 'mumu']:
            df, params = presel_ll(df, cat, ecm, dataset, test)
        elif cat == 'qq':
            df, params = presel_qq(df, cat, ecm, dataset, test, jan)
        else:
            raise ValueError(f'{cat = } not supported, choose between [ee, mumu, qq]')
        return df, params

    # _____________________________________________________
    # Mandatory: output function defining branches to save
    def output() -> list[str]:
        """Return list of output branches to save from processed events.

        Returns:
            list: Names of kinematic variables and event properties to output as ROOT branches
        """
        if cat in ['ee', 'mumu']:
            return sorted(branch_list_ll) + sorted(get_systs_list_ll(cat))
        elif cat == 'qq':
            return sorted(branch_list_qq) + sorted(get_systs_list_qq())
        else:
            raise ValueError(f'{cat = } is not supported, choose between [ee, mumu, qq]')
