/* +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
Copyright (c) 2023 of Nicholas Herringer and Siva Dasetty.

The PINESPIV module is free software: you can redistribute it and/or modify
it under the terms of the GNU Lesser General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

The PINESPIV module is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU Lesser General Public License for more details.

You should have received a copy of the GNU Lesser General Public License
along with plumed.  If not, see <http://www.gnu.org/licenses/>.
+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++ */
#include "colvar/Colvar.h"
#include "colvar/ActionRegister.h"
#include "core/PlumedMain.h"
#include "core/ActionWithVirtualAtom.h"
#include "tools/NeighborList.h"
#include "tools/SwitchingFunction.h"
#include "tools/PDB.h"
#include "tools/Pbc.h"
#include "tools/Stopwatch.h"

// -- SD header file for PINESPIV
#include "PINESPIV.h"

#include <string>
#include <cmath>
#include <iostream>
#include <stdio.h>

using namespace std;

namespace PLMD
{
namespace PINESPIV
{

//+PLUMEDOC PINESPIVMOD_COLVAR PINESPIV
/*

******************WARNING: ONLYDIRECT FUNCTIONALITY HAS ONLY BEEN TESTED FOR AR13**********************************

\par Examples

\plumedfile
PINESPIV ...
LABEL=PINESPIV
PRECISION=1000
NLIST
ONLYCROSS
REF_FILE=md.pdb
PINESPIVATOMS=5
ATOMTYPES=NA,CL,OW,HW1,HW2
SFACTOR=1.0,1.0,1.0,1.0,1.0
SORT=1.0,1.0,1.0,1.0,1.0
SWITCH1={RATIONAL R_0=0.38 MM=12 NN=6}
SWITCH2={RATIONAL R_0=0.35 MM=12 NN=6}
SWITCH3={RATIONAL R_0=0.41 MM=12 NN=6}
SWITCH4={RATIONAL R_0=0.40 MM=12 NN=6}
SWITCH5={RATIONAL R_0=0.28 MM=12 NN=6}
NL_CUTOFF=5.0,1.5,1.5,1.5,1.5
NL_STRIDE=10.0,10.0,10.0,10.0,10.0
NL_SKIN=0.1,0.1,0.1,0.1,0.1
PINESPIVREP
NL_CONSTANT_SIZE=10
... PINESPIV
PRINT STRIDE=1 ARG=PINESPIV FILE=PINESPIV_trj
\plumedfile

This module is designed for compatability with the ANN module. The following is an example of a plumed.dat file using both modules:
\plumedfile
PINESPIV ...
LABEL=PINESPIV
PRECISION=1000
NLIST
ONLYCROSS
REF_FILE=md.pdb
PINESPIVATOMS=5
ATOMTYPES=NA,CL,OW,HW1,HW2
SFACTOR=1.0,1.0,1.0,1.0,1.0
SORT=1.0,1.0,1.0,1.0,1.0
SWITCH1={RATIONAL R_0=0.38 MM=12 NN=6}
SWITCH2={RATIONAL R_0=0.35 MM=12 NN=6}
SWITCH3={RATIONAL R_0=0.41 MM=12 NN=6}
SWITCH4={RATIONAL R_0=0.40 MM=12 NN=6}
SWITCH5={RATIONAL R_0=0.28 MM=12 NN=6}
NL_CUTOFF=5.0,1.5,1.5,1.5,1.5
NL_STRIDE=10.0,10.0,10.0,10.0,10.0
NL_SKIN=0.1,0.1,0.1,0.1,0.1
PINESPIVREP
NL_CONSTANT_SIZE=10
... PINESPIV

ANN ...
LABEL=ann
ARG=PINESPIV.*
NUM_LAYERS=6
NUM_NODES=61,64,32,16,3,3
ACTIVATIONS=BNTanh,BNTanh,BNTanh,BNTanh,Linear
WEIGHTS0=                                                                                                        1,1           Top
WEIGHTS1=
WEIGHTS2=
BIASES0=
BIASES1=
BIASES2=
... ANN

PBMETAD ...
ARG=ann.node-0,ann.node-1,ann.node-2 SIGMA=0.1,0.1,0.1 HEIGHT=1.2
TEMP=300 PACE=500 BIASFACTOR=2 LABEL=pb
FILE=hills_pc0.out,hills_pc1.out,hills_pc2.out
GRID_MIN=-2.5,-2.5,-2.5 GRID_MAX=2.5,2.5,2.5 GRID_BIN=5000,5000,5000
... PBMETAD
PRINT STRIDE=1 ARG=ann.node-0,ann.node-1,ann.node-2,pb.bias FILE=colvar.out
\plumedfile


*/
//+ENDPLUMEDOC


PLUMED_REGISTER_ACTION(PINESPIV,"PINESPIV")

void PINESPIV::registerKeywords( Keywords& keys )
{
  Colvar::registerKeywords( keys );
  keys.add("numbered","SWITCH","The switching functions parameter."
           "You should specify a Switching function for all PINESPIV blocks."
           "Details of the various switching "
           "functions you can use are provided on \\ref switchingfunction.");
  keys.add("compulsory","PRECISION","the precision for approximating reals with integers in sorting.");
  keys.add("compulsory","REF_FILE","PDB file name that contains the information about system connectivity and labels.");
  keys.add("compulsory","PINESPIVATOMS","Number of atoms to use for PINESPIV.");
  keys.add("compulsory","SORT","Whether to sort or not the PINESPIV block.");
  keys.add("compulsory","ATOMTYPES","The atom types to use for PINESPIV.");
  keys.add("optional","SFACTOR","Scale the PINESPIV-distance by such block-specific factor");
  keys.add("optional","VOLUME","Scale atom-atom distances by the cubic root of the cell volume. The input volume is used to scale the R_0 value of the switching function. ");
  keys.add("optional","UPDATEPINESPIV","Frequency (in steps) at which the PINESPIV is updated.");
  keys.add("optional","ELEMENTNUMBER","Number of distances");
  keys.addFlag("TEST",false,"Print the actual and reference PINESPIV and exit");
  keys.addFlag("ONLYCROSS",false,"Use only cross-terms (A-B, A-C, B-C, ...) in PINESPIV");
  keys.addFlag("ONLYDIRECT",false,"Use only direct-terms (A-A, B-B, C-C, ...) in PINESPIV");
  keys.addFlag("DIRCROSS",false,"Use only direct-terms (A-A, B-B, C-C, A-B, A-C ...) in PINESPIV");
  keys.addFlag("DERIVATIVES",false,"Activate the calculation of the PINESPIV for every class (needed for numerical derivatives).");
  keys.addFlag("NLIST",false,"Use a neighbor list for distance calculations.");
  keys.addFlag("SERIAL",false,"Perform the calculation in serial - for debug purpose");
  keys.addFlag("TIMER",false,"Perform timing analysis on heavy loops.");
  keys.add("optional","NL_CONSTANT_SIZE","Fix the number of elements in all blocks to be constant. Blocks which have a total number of possible elements less than the chosen constant size will not be affected.");
  keys.add("optional","NL_CUTOFF","Neighbor lists cutoff.");
  keys.add("optional","NL_STRIDE","Update neighbor lists every NL_STRIDE steps. When post-processing a trajectory a stride of 1 should always be used.");
  keys.add("optional","NL_SKIN","The maximum atom displacement tolerated for the neighbor lists update.");
  // -- SD Flag for writing PINESPIV values in a single file when using plumed driver.
  keys.addFlag("WRITEPINESPIVTRAJ",false,"Flag to enable or disable writing PINESPIV_representation when using plumed driver.");
  // -- SD Variables to control frequency of writing PINESPIV values and ANN PINESPIV derivatives during simulation.
  keys.add("optional","WRITEPINESPIVSTRIDE","STRIDE to write PINESPIV_representation.");
  componentsAreNotOptional(keys);
  // Changing "COMPONENTS" to "default" and slightly modifying the name. Added components for ANN_SUM_DERIV
  keys.addOutputComponent("ELEMENT", "default", "Elements of the PINESPIV block. The position in the N choose 2 interactions (i) and the neighbor in the neighbor list (j) is given as PINESPIV-i-j.");
  //keys.addOutputComponent("ANNSUMDERIV", "default", "2D array of PINESPIV element partial derivatives (used with ANN module).");
  keys.addFlag("ENABLE_LOG",false,"Flag to enable logging.");
  keys.reset_style("SWITCH","compulsory");
}

PINESPIV::PINESPIV(const ActionOptions&ao):
  PLUMED_COLVAR_INIT(ao),
  pbc(true),
  serial(false),
  timer(false),
  NL_const_size(0),
  updatePINESPIV(1),
  Nprec(1000),
  Natm(1),
  Nlist(1),
  NLsize(1),
  Fvol(1.),
  m_PINESPIVdistance(0.),
  solv_blocks(0),
  scaling(std:: vector<double>(Nlist)),
  r00(std:: vector<double>(Nlist)),
  nl_skin(std:: vector<double>(Nlist)),
  fmass(std:: vector<double>(Nlist)),
  dosort(std:: vector<bool>(Nlist)),
  compos(std:: vector<Vector>(NLsize)),
  sw(std:: vector<string>(Nlist)),
  nl(std:: vector<NeighborList *>(Nlist)),
  nl_small(std:: vector<NeighborList *>(Nlist)),
  nlcom(std:: vector<NeighborList *>(NLsize)),
  m_deriv(std:: vector<Vector>(1)),
  ds_array(std:: vector<double>(1)),
  ann_deriv(std:: vector<std:: vector<Vector> >(1)),
  PINESPIV_Pair0(std:: vector<int>(1)),
  PINESPIV_Pair1(std:: vector<int>(1)),
  Plist(std:: vector<std:: vector<AtomNumber> >(1)),
  listall(std:: vector<AtomNumber>(1)),
  AtomToResID_Dict(std:: vector<unsigned>(1)),
  NList_OW_blocks(std:: vector<unsigned>(1)),
  NList_HW_blocks(std:: vector<unsigned>(1)),
  listreduced(std:: vector<AtomNumber>(1)),
  listnonwater(std:: vector<AtomNumber>(1)),
  atype(std:: vector<string>(1)),
  nl_cut(std:: vector<double>(Nlist)),
  nl_st(std:: vector<int>(Nlist)),
  Svol(false),
  cross(true),
  direct(true),
  dircross(true),
  doneigh(false),
  test(false),
  CompDer(false),
  // SD -- local variables corresponding to user defined flags.
  writePINESPIVtraj(false),
  writestride(false),
  writePINESPIVstride(-1),
  cart2PINESPIV(true),
  com(false),
  // SD -- used in prepare function.
  invalidateList(true),
  firsttime(true),
  enableLog(false)
{
	if(keywords.exists("ENABLE_LOG")) {
		parseFlag("ENABLE_LOG",enableLog);
	}

  	if (enableLog) {
		log << "Starting PINESPIV Constructor\n";
  	}

  	// Precision on the real-to-integer transformation for the sorting

  	// Precision on the real-to-integer transformation for the sorting
  	parse("PRECISION",Nprec);
  	if(Nprec<2) error("Precision must be => 2");

  	// PBC
  	bool nopbc=!pbc;
  	parseFlag("NOPBC",nopbc);
  	pbc=!nopbc;
  	if (enableLog) {
    		if(pbc) {
      			log << "Using Periodic Boundary Conditions\n";
    		} 	
		else  {
      			log << "Isolated System (NO PBC)\n";
    		}
  	}

  	// SERIAL/PARALLEL
  	parseFlag("SERIAL",serial);
  	if (enableLog) {
    		if(serial) {
      			log << "Serial PINESPIV construction\n";
    		} 
		else     {
      		log << "Parallel PINESPIV construction\n";
    		}
  	}

  	// Derivatives
  	parseFlag("DERIVATIVES",CompDer);
  	if (enableLog) {
  		if(CompDer) {log << "Computing Derivatives\n";}
  	}

  	// Timing
  	parseFlag("TIMER",timer);
  	if(timer) {
    		if (enableLog) {
      			log << "Timing analysis\n";
    		}
    	stopwatch.start();
    	stopwatch.pause();
  	}

  	// Test
  	parseFlag("TEST",test);

  	// Constant Neighbor List Size
  	if(keywords.exists("NL_CONSTANT_SIZE")) {
    		parse("NL_CONSTANT_SIZE",NL_const_size);
  	}

  	// UPDATEPINESPIV
  	if(keywords.exists("UPDATEPINESPIV")) {
		parse("UPDATEPINESPIV",updatePINESPIV);
  	}


  	// PINESPIV direct and cross blocks
  	bool oc=false,od=false,dc=false;
  	parseFlag("ONLYCROSS",oc);
  	parseFlag("ONLYDIRECT",od);
  	parseFlag("DIRCROSS",dc);
  	if (oc&&od) {
    		error("ONLYCROSS and ONLYDIRECT are incompatible options!");
  	}
	else if(oc) {
    		direct=false;
    		if (enableLog) {
      			log << "Using only CROSS-PINESPIV blocks\n";
    		}
  	}
	else if(od) {
    		cross=false;
    		if (enableLog) {
      			log << "Using only DIRECT-PINESPIV blocks\n";
    		}
  	}
  	else if(dc) {
    		cross=false;direct=false;
    		if (enableLog) {
      			log << "Using only dircross-PINESPIV blocks\n";
    		}
  	}

  	// Atoms for PINESPIV
  	parse("PINESPIVATOMS",Natm);
  	atype.resize(Natm);
  	parseVector("ATOMTYPES",atype);

  	// Reference PDB file
  	parse("REF_FILE",ref_file);
  	PDB mypdb;
  	FILE* fp=fopen(ref_file.c_str(),"r");
  	if (fp!=NULL) {
    		if (enableLog) {
      			log<<"Opening PDB file with reference frame: "<<ref_file.c_str()<<"\n";
    		}
    	mypdb.readFromFilepointer(fp,plumed.getAtoms().usingNaturalUnits(),0.1/atoms.getUnits().getLength());
    	fclose (fp);
  	} 
	else {
    	error("Error in reference PDB file");
  	}

  	// Build COM/Atom lists of AtomNumbers (this might be done in PBC.cpp)
  	// Atomlist or Plist used to build pair lists
  	Plist.resize(Natm);
  	// NLsize is the number of atoms in the pdb cell
  	NLsize=mypdb.getAtomNumbers().size();
  	// In the following P stands for Point (either an Atom or a COM)
  	// Presind (array size: number of residues) contains the contains the residue number
  	//   this is because the residue numbers may not always be ordered from 1 to resnum
  	std:: vector<unsigned> Presind;
  	// Build Presind
  	for (unsigned i=0; i<NLsize; i++) {
    		unsigned int rind=mypdb.getResidueNumber(mypdb.getAtomNumbers()[i]);
    		bool oldres=false;
    		for (unsigned j=0; j<Presind.size(); j++) {
      			if(rind==Presind[j]) {
        			oldres=true;
      			}
    		}
    		if(!oldres) {
      			Presind.push_back(rind);
    		}
  	}
  

  	// Pind0 is the atom/COM used in Nlists (for COM Pind0 is the first atom in the pdb belonging to that COM)
  	unsigned Pind0size;
  	Pind0size=NLsize;
  	std:: vector<unsigned> Pind0(Pind0size);

  	// Build lists of Atoms/COMs for NLists
  	//   comatm filled also for non_COM calculation for analysis purposes
  	unsigned countIndex = 0;
  	for (unsigned j=0; j<Natm; j++) {
    		for (unsigned i=0; i<Pind0.size(); i++) {
      			Pind0[i]=0;
    		}
    		for (unsigned i=0; i<mypdb.getAtomNumbers().size(); i++) {
      			// Residue/Atom AtomNumber: used to build NL for COMS/Atoms pairs.
      			AtomNumber anum=mypdb.getAtomNumbers()[i];
      			// ResidueName/Atomname associated to atom
      			string rname=mypdb.getResidueName(anum);
      			string aname=mypdb.getAtomName(anum);
      			// Index associated to residue/atom: used to separate COM-lists
      			unsigned aind=anum.index();
      			// This builds lists for NL
      			string Pname;
      			unsigned Pind;
      			Pname=aname;
      			Pind=aind;
      
      			if(Pname==atype[j]) {
        			if(Pind0[Pind]==0) {
          				// adding the atomnumber to the atom/COM list for pairs
          				// SD local variable of type AtomNumber. Its value is set using countIndex.
          				AtomNumber ati;
          				ati.setIndex(countIndex);
          				Plist[j].push_back(ati); //anum) -- SD (previously, it is same as atom number in PDB file).;
          				Pind0[Pind]=aind+1;
          				//log << "Pind : " << Pind << " " << aind << " " << countIndex << "\n";
          				countIndex += 1;
        			}
      			}
    		}
	}

  	// SD This is to build the list with the atoms required for PINESPIV.
  	// std:: vector<AtomNumber> listall;
  	listall.clear();
  	// AtomToResID is used to ensure that all relevant atoms from a water
  	// molecule are considered by matching their residue ID. AtomToResID
  	// uses the same indexing as listall for easy comparison between atom
  	// IDs and their corresponding residue ID.
  	AtomToResID_Dict.clear();
  	for (unsigned j=0; j<Natm; j++) {
    		for (unsigned i=0; i<mypdb.getAtomNumbers().size(); i++) {
      			// SD --- including only user defined atom types;
      			AtomNumber at_num = mypdb.getAtomNumbers()[i];                                                                        
      			// ResidueName/Atomname associated to atom                                                                        
      			string at_name = mypdb.getAtomName(at_num);                                                                             
      			if(at_name == atype[j]) {
          			// -- SD listall should contain the actual atom numbers in the PDB file.
        			listall.push_back(at_num);
      			} 
    		}                                                                                                                 
  	}
  

  	// PINESPIV blocks and Neighbour Lists
  	unsigned Nlist=0;
  	// Direct adds the A-A ad B-B blocks (N)
  	if(direct) {
    		Nlist=Nlist+unsigned(Natm);
  	}
  	// Cross adds the A-B blocks (N*(N-1)/2)
  	else if(cross) {
    		//Plist[0].size()
    		Nlist=Nlist+unsigned(double(Natm*(Natm-1))/2.);
    		// If water oxygens and water hydrogens are included
    		// there will be an undesirable interaction block corresponding to
    		// OW-HW. This removes that block from the total block count (Nlist)
  	}
  	// Cross adds the A-B blocks (N*(N-1)/2) and the A-A ad B-B blocks (N)
  	else if(dircross) {
    		Nlist=Nlist+unsigned(double(Natm*(Natm-1))/2.)-1 +unsigned(Natm)-2;
  	}
	log << "Nlist " << Nlist << " Natm " << Natm << '\n';
	// PINESPIV scaled option
  	scaling.resize(Nlist);
  	for(unsigned j=0; j<Nlist; j++) {
    		scaling[j]=1.;
  	}

  	if(keywords.exists("SFACTOR")) {
   		parseVector("SFACTOR",scaling);
  	}

  	// Added STRIDE to write PINESPIV representation and ANN sum derivatives -- SD
  	if(keywords.exists("WRITEPINESPIVTRAJ")){
    		parseFlag("WRITEPINESPIVTRAJ",writePINESPIVtraj);
  	}
  	if(keywords.exists("WRITEPINESPIVSTRIDE")) { 
    		parse("WRITEPINESPIVSTRIDE",writePINESPIVstride);
  	}
  	if (writePINESPIVstride != -1) {
    		writestride=true;
  	}

  	// Neighbour Lists option
  	parseFlag("NLIST",doneigh);
  	nl.resize(Nlist);
  	nl_small.resize(Nlist);
  	nl_skin.resize(Nlist);
  	nl_cut.resize(Nlist,0.);
  	nl_st.resize(Nlist,0);
  	if(doneigh) {
	  	parseVector("NL_CUTOFF",nl_cut);
	  	parseVector("NL_STRIDE",nl_st);
	  	parseVector("NL_SKIN",nl_skin);
          	for (unsigned j=0; j<Nlist; j++) {
		  	if(nl_cut[j]<=0.0) error("NL_CUTOFF should be explicitly specified and positive");
		  	if(nl_st[j]<=0) error("NL_STRIDE should be explicitly specified and positive");
		  	if(nl_skin[j]<=0.) error("NL_SKIN should be explicitly specified and positive");
		  	nl_cut[j]=nl_cut[j]+nl_skin[j];
          	}
	  	if (enableLog) {
		  	log << "Creating Neighbor Lists \n";
	  	}
	  	// SD -- nlall is a neighbor list created using list all. nl_cut[0] and nl_st[0] are probably not needed.
	  	// // WARNING: is nl_cut meaningful here?
          	nlall= new NeighborList(listall,true,pbc,getPbc(),comm,nl_cut[0],nl_st[0]);
		unsigned ncnt=0;
    		// Direct blocks AA, BB, CC, ...
    		if(direct) {
      			for (unsigned j=0; j<Natm; j++) {
        			nl[ncnt]= new NeighborList(Plist[j],true,pbc,getPbc(),comm,nl_cut[j],nl_st[j]);
        			ncnt+=1;
      			}
    		}
    		// Cross blocks AB, AC, BC, ...
		else if(cross) {
      			// -- SD No changes here. nl depends on Plist for each j. Plist for each j = [0, Num of atoms of type j]
      			// -- SD example: if j=0 corresponds to C1, Plist[0] = [0] because there is only one C1; if is OW, it is [0, 1, 2, ... Nwaters]
      			for (unsigned j=0; j<Natm; j++) {
        			for (unsigned i=j+1; i<Natm; i++) {
          				// This accounts for the case where Nlist != Natm*(Natm-1)/2 (when solv_blocks = 3)
          				if (ncnt < Nlist) {
            					nl[ncnt]= new NeighborList(Plist[i],Plist[j],true,false,pbc,getPbc(),comm,nl_cut[ncnt],nl_st[ncnt]);
          				}
          			ncnt+=1;
        			}
      			}
    		}
    		// Cross blocks AA, BB, CC, AB, AC, BC, ...
		else if(dircross) {
      			for (unsigned j=0; j<Natm-2; j++) {
          			nl[ncnt]= new NeighborList(Plist[j],true,pbc,getPbc(),comm,nl_cut[j],nl_st[j]);
          			ncnt+=1;
      			}
      			for (unsigned j=0; j<Natm-2; j++) {
        			for (unsigned i=j+1; i<Natm; i++) {
          				if (ncnt < Nlist) {
            					nl[ncnt]= new NeighborList(Plist[i],Plist[j],true,false,pbc,getPbc(),comm,nl_cut[ncnt],nl_st[ncnt]);
           	 				//log << "neighbor list : " << nl[ncnt].getNeighbors(0) << " \n";
          				}
          				ncnt+=1;
        			}
      			}
    		}

	}
	else {
    		if (enableLog) {
      			log << "WARNING: Neighbor List not activated this has not been tested!!  \n";
    		}
    		for (unsigned j=0; j<Nlist; j++) {
      			nl[j]= new NeighborList(Plist[j],Plist[j],true,true,pbc,getPbc(),comm);
    		}
  	}
  	// Output Nlist
  	if (enableLog) {
    		//log << "Total Nlists: " << Nlist << " \n";
    		for (unsigned j=0; j<Nlist; j++) {
      			log << "  list " << j+1 << "   size " << nl[j]->size() << " \n";
    		}
  	}

  	// Sorting
  	dosort.resize(Nlist);
  	std:: vector<int> ynsort(Nlist);
  	parseVector("SORT",ynsort);
  	if(cart2PINESPIV) {
    		for (unsigned i=0; i<Nlist; i++) {
      			if(ynsort[i]==0) {
        			dosort[i]=false;
      				log << "Using unscaled atom distances \n";
			} else {
        			dosort[i]=true;
			}
    		}
  	}

  	r00.resize(Nlist);
  	sw.resize(Nlist);
  	for (unsigned j=0; j<Nlist; j++) {
    		if( !parseNumbered( "SWITCH", j+1, sw[j] ) ) break;
  	}
  	if(CompDer) {
    		// Set switching function parameters here only if computing derivatives
    		//   now set at the beginning of the dynamics to solve the r0 issue
    		if (enableLog) {
      			log << "Switching Function Parameters \n";
    		}
    		sfs.resize(Nlist);
    		std::string errors;
    		for (unsigned j=0; j<Nlist; j++) {
      			sfs[j].set(sw[j],errors);
      			std::string num;
      			Tools::convert(j+1, num);
      			if( errors.length()!=0 ) {error("problem reading SWITCH" + num + " keyword : " + errors );}
      			r00[j]=sfs[j].get_r0();
      			if (enableLog) {
        			log << "  Swf: " << j << "  r0=" << (sfs[j].description()).c_str() << " \n";
      			}
    		}
  	}


  	// build the rPINESPIV distances (transformation and sorting is done afterwards)
  	if (enableLog) {
    		if(CompDer) {
      			log << "  PINESPIV  |  block   |     Size      |     Zeros     |     Ones      |" << " \n";
    		}
  	}
  	checkRead();
  	// Create components of PINESPIV

  	// cPINESPIV hasn't been created yet so it can't be used in the loop.
  	// The loop is set up generally as N(N-1)/2. 
  	// The if/else statement accounts for there being >1 elements in the solute-solvent blocks, 
  	// and expects that the interaction with solvent is the last block of the each solute atom's interactions
  	// Total count keeps a running tally of the elements in the entire PINESPIV so that there will be an equal number of components.
  	unsigned total_count=0;
  	if(dircross) {
	  	unsigned elements = 0;
	  	for(unsigned j = 0; j < Natm-2; j++) {
			elements +=  Plist[j].size()*(Plist[j].size()-1)/2;
		}
		for(unsigned j = 0; j < Natm-2; j++) {
		  	for(unsigned i = j+1; i < Natm; i++) {
				  	elements += Plist[i].size()*Plist[j].size();
		  	}
	  	}
	  	for(unsigned j = 0; j < elements; j++) {
		  	string comp = "ELEMENT-" + to_string(total_count);
		  	addComponentWithDerivatives(comp);
      		  	componentIsNotPeriodic(comp);
      		  	total_count +=1;
	  	}
  	}


  	requestAtoms(nlall->getFullAtomList());

  	//log << "listreduced : " << listreduced.size() << "\n";

	log << "total_count " << total_count << "\n";
  	if(cross){
	  	ann_deriv.resize(listall.size());
  	}
  	if(direct){
	  	ann_deriv.resize(listall.size()*(listall.size()-1)*0.5);
  	}
  	if(dircross){
	  	ann_deriv.resize(listall.size());
  	}
 	// printf("TOTAL COUNT :%d\n\n\n", total_count);
  	//log << " total_count: " << total_count << "\n";
  	for (unsigned i = 0; i < ann_deriv.size(); i++) {
	  	ann_deriv[i].resize(total_count);
  	}
  	ds_array.resize(total_count);
}

// The following deallocates pointers
PINESPIV::~PINESPIV()
{
	for (unsigned j=0; j<Nlist; j++) {
    		delete nl[j];
  	}
  	for(unsigned j=0; j<Nlist; j++) {
    		delete nl_small[j];
  	}
  	delete nlall;
}
void PINESPIV::prepare() {
}
void PINESPIV::calculate()
{
	// Local variables
  	// The following are probably needed as static arrays
	unsigned int Nlist=nl.size();
  	static int prev_stp=-1;
  	static int init_stp=1;
  	static std:: vector<std:: vector<Vector> > prev_pos(Nlist);
  	static std:: vector<std:: vector<double> > cPINESPIV(Nlist);
  	static std:: vector<std:: vector<int> > Atom0(Nlist);
  	static std:: vector<std:: vector<int> > Atom1(Nlist);
  	std:: vector<std:: vector<int> > A0(Nprec);
  	std:: vector<std:: vector<int> > A1(Nprec);
  	size_t stride=1;
  	unsigned rank=0;
	
  	if(!serial) {
    		stride=comm.Get_size();
    		rank=comm.Get_rank();
  	} else {
    		stride=1;
    		rank=0;
  	}

  	// Transform (and sort) the rPINESPIV before starting the dynamics
  	if (((prev_stp==-1) || (init_stp==1)) &&!CompDer) {
    		if(prev_stp!=-1) {init_stp=0;}
    			// Calculate the volume scaling factor
    		//Set switching function parameters
    		if (enableLog) {
     			log << "\n";
      			log << "REFERENCE PDB # " << prev_stp+2 << " \n";
    		}
    		// Set switching function parameters here only if computing derivatives
    		//   now set at the beginning of the dynamics to solve the r0 issue
    		if (enableLog) {
      			log << "Switching Function Parameters \n";
    		}
    		sfs.resize(Nlist);
    		std::string errors;
    		for (unsigned j=0; j<Nlist; j++) {
	    		sfs[j].set(sw[j],errors);
	    		std::string num;
      			Tools::convert(j+1, num);
      			if( errors.length()!=0 ) error("problem reading SWITCH" + num + " keyword : " + errors );
      			r00[j]=sfs[j].get_r0();
      			if (enableLog) {
        			log << "  Swf: " << j << "  r0=" << (sfs[j].description()).c_str() << " \n";
     	 		}
    		}
  	}
  	// Do the sorting only once per timestep to avoid building the PINESPIV N times for N rPINESPIV PDB structures!
  	if ((getStep()>prev_stp)||CompDer) {
		if (enableLog) {
      			if (CompDer) log << " Step " << getStep() << "  Computing Derivatives NON-SORTED PINESPIV \n";
    		}
    		Vector ddist;
    		// Global to local variables
    		// Build "Nlist" PINESPIV blocks
		for(unsigned j=0; j<Nlist; j++) {
      			if(dosort[j]) {
        			// from global to local variables to speedup the for loop with if statements
        			bool dopbc=pbc;
        			// Vectors collecting occupancies: OrdVec one rank, OrdVecAll all ranks
        			std:: vector<unsigned> OrdVec(Nprec,0);
        			cPINESPIV[j].resize(0);
        			Atom0[j].resize(0);
        			Atom1[j].resize(0);
        			// Building distances for the PINESPIV vector at time t
        			if(timer) stopwatch.start("1 Build cPINESPIV");
        			if((getStep()+1)%nlall->getStride()==0) {
					for(unsigned i=rank; i<nl[j]->size(); i+=stride) {
						unsigned i0=(nl[j]->getClosePairAtomNumber(i).first).index();
            					unsigned i1=(nl[j]->getClosePairAtomNumber(i).second).index();
            					Vector Pos0,Pos1;
						Pos0=getPosition(i0);
              					Pos1=getPosition(i1);
            					if(dopbc) {
            						  ddist=pbcDistance(Pos0,Pos1);
            					} else {
            						  ddist=delta(Pos0,Pos1);
            					}
            					double df=0.;
            					//Integer sorting ... faster!
            					//Transforming distances with the Switching function + real to integer transformation
            					int Vint=int(sfs[j].calculate(ddist.modulo()*Fvol, df)*double(Nprec-1)+0.5);
            					// Enables low precision with standard PINESPIV sizes.
            					if(cart2PINESPIV) {
              						if(Vint == 0) {
                						Vint = 1;
              						}
            					}

            					//Integer transformed distance values as index of the Ordering Vector OrdVec
            					OrdVec[Vint]+=1;
            					//Keeps track of atom indices for force and virial calculations
            					A0[Vint].push_back(i0);
            					A1[Vint].push_back(i1);
          				}
          			

  				}
				for(unsigned i=1; i<Nprec; i++) {
            				for(unsigned m=0; m<OrdVec[i]; m++) {
              					cPINESPIV[j].push_back(double(i)/double(Nprec-1));
              					Atom0[j].push_back(A0[i][m]);
              					Atom1[j].push_back(A1[i][m]);
            				}
          			}
			}
		}
	}                                    
  	Vector distance;
	double dfunc=0.;
  	// SD countLoopLimit for debugging.
  	if(timer) stopwatch.start("4 Build For Derivatives");
  	// non-global variables Nder and Scalevol defined to speedup if structures in cycles

  	if(cart2PINESPIV) {
    		for(unsigned j=0; j<ann_deriv.size(); j++) {
      			for(unsigned i=0; i<ann_deriv[j].size(); i++) {
        			for(unsigned k=0; k<3; k++) {ann_deriv[j][i][k]=0.;}
      			}
    		}
    		for(unsigned j=0; j<3; j++) {
      			for(unsigned k=0; k<3; k++) {
        			m_virial[j][k]=0.;
      			}
    		}
    		// resize vectors to the appropriate sizes and set starting values to zero --NH
    
    		PINESPIV_Pair0.resize(ds_array.size());
    		PINESPIV_Pair1.resize(ds_array.size());

    		unsigned PINESPIV_element=0;
    		for(unsigned j=0; j<Nlist; j++) {
      			unsigned limit=0;
      			limit = cPINESPIV[j].size();
			unsigned start_val=0;

      			for(unsigned i=start_val; i<limit; i++) {
        			//log << "i : " << i << " \n";
        			unsigned i0=0;
        			unsigned i1=0;
        			// Atom0 and Atom1 are lists that index atoms for PINESPIV elements
        			i0=Atom0[j][i];
        			// Record the atom IDs for the PINESPIV elements of interest --NH
        			PINESPIV_Pair0[PINESPIV_element] = i0;
        			i1=Atom1[j][i];
        			PINESPIV_Pair1[PINESPIV_element] = i1;

        			// Pos0 and Pos1 are 1x3 vectors that hold the xyz coordinates of the indexed atoms
        			Vector Pos0,Pos1;
        			Pos0=getPosition(i0);
        			Pos1=getPosition(i1);
        			// distance is also a 1x3 vector of the xyz distances between the two atoms after consideration of the pbc
        			distance=pbcDistance(Pos0,Pos1);
        			dfunc=0.;
        			// dm is a scalar value that is the magnitude of the distance between the atoms
        
       				double dm=distance.modulo();
        			//log << "dm : " << dm << " \n";
        			// sfs[j] is the parameters for the switching function, which can be chosen to be different for different blocks
        			// In this case, all blocks use the same switching function so all sfs[j] are the same function.
        			// Used with .calculate(dm*Fvol, dfunc), the PINESPIV element value is returned and the derivative stored in dfunc

        			double ds_element=0.;
        			// Create the ds_array one element at a time --NH
        			ds_element = scaling[j]*dfunc*dm;
        			ds_array[PINESPIV_element] = ds_element;
        			// Create 1x3 vector of (dr/dx,dr/dy,dr/dz) --NH
        			Vector dr_dcoord = distance/dm;
        
        			// the xyz components of the distance between atoms is scaled by tmp and added or subtracted to reflect
        			// that distance is calculated as Pos1 - Pos0
        			// Calculate ann_deriv values for the current PINESPIV element in the loop --NH
        			ann_deriv[i0][PINESPIV_element] = -ds_element*dr_dcoord;
        			ann_deriv[i1][PINESPIV_element] =  ds_element*dr_dcoord;
				// This m_virial is likely not correct but has been included in case it is necessary to test the code --NH
        			m_virial    -= ds_element*Tensor(distance,distance); // Question
        			PINESPIV_element += 1;

      			}
    		}
    
	}
  	prev_stp=getStep();

  	//Timing
  	if(timer) stopwatch.stop("4 Build For Derivatives");
  	if (enableLog) {
    		if(timer) {
      			log.printf("Timings for action %s with label %s \n", getName().c_str(), getLabel().c_str() );
      			log<<stopwatch;
    		}
  	}
  	unsigned total_count=0;
  	for (unsigned j = 0; j < Nlist; j++) {
    		unsigned limit=0;
    		limit = cPINESPIV[j].size();
    		unsigned start_val=0;

    		for (unsigned i = start_val; i < limit; i++) {
      			string comp = "ELEMENT-" + to_string(total_count);
      			Value* valueNew=getPntrToComponent(comp);
      			valueNew -> set(cPINESPIV[j][i]);
      			// Pass the 3D array to the plumed core --NH
      			// A 2D array is passed for each PINESPIV element (component) --NH
      			for(unsigned k=0; k<ann_deriv.size(); k++) {
        			setAtomsDerivatives(valueNew, k, ann_deriv[k][total_count]);
      			}
      			total_count += 1;
    		}
  	}

}
//Close Namespaces at the very beginning
}
}
