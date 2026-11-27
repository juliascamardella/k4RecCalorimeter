#ifndef SimulateSiPMDualReadout_h
#define SimulateSiPMDualReadout_h 1

#include "edm4hep/CaloHitSimCaloHitLinkCollection.h"
#include "edm4hep/CalorimeterHitCollection.h"
#include "edm4hep/SimCalorimeterHitCollection.h"

#include "k4FWCore/DataHandle.h"
#include "k4Interface/IGeoSvc.h"

#include "DDSegmentation/BitFieldCoder.h"

#include "Gaudi/Algorithm.h"
#include "GaudiKernel/IRndmGenSvc.h"
#include "GaudiKernel/RndmGenerators.h"
#include "GaudiKernel/ServiceHandle.h"

#include <array>
#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#if __has_include("SiPMSensor.h")
#include "SiPMSensor.h"
#elif __has_include("sipm/SiPMSensor.h")
#include "sipm/SiPMSensor.h"
#endif

/** @class SimulateSiPMDualReadout
 *
 *  SCEPCal crystals: from the TRUTH photon counts at the crystal readout face, separated by ORIGIN
 *  (SIM: SCEPCal_MainScounts = scintillation photons, SCEPCal_MainCcounts = Cherenkov photons),
 *  to the two SiPM channels S and C (output: SCEPCal_digi_scint, SCEPCal_digi_cheren).
 *
 *  For every photon of origin o (scint, cheren) in a crystal of depth d, ONE multinomial trial:
 *      p.e. in S SiPM   with probability  aS[d] * epsS(o)
 *      p.e. in C SiPM   with probability  aC[d] * epsC(o)
 *      nothing          otherwise
 *  a = SiPM area / crystal face, eps = <PDE * T_filter> averaged over the spectrum of origin o.
 *  A photon reaches AT MOST one SiPM: the two channels are filled in the same trial. This is what
 *  keeps the photostatistics of S and C independent (Poisson splitting). Two independent binomial
 *  thinnings of the same N (one algorithm per channel) would add a spurious covariance pS*pC*<N>.
 *
 *  Each channel therefore contains both origins ("cross-contamination"); the time profile follows the
 *  ORIGIN of the p.e.: scintillation decay sampled per p.e., Cherenkov prompt.
 *  Then the SiPM response (SimSiPM) for each channel, with its own sensor.
 *
 *  Links: each digi hit is linked to the SIM hit of each origin that contributed, with
 *  weight = fraction of the p.e. of the hit coming from that origin (truth of the contamination).
 *
 *  @author Julia Scamardella (built from SimulateSiPMwithContrib, L. Pezzotti)
 */
class SimulateSiPMDualReadout : public Gaudi::Algorithm {
public:
  SimulateSiPMDualReadout(const std::string& name, ISvcLocator* svcLoc);
  virtual ~SimulateSiPMDualReadout() {};

  StatusCode initialize();
  StatusCode execute(const EventContext&) const;
  StatusCode finalize();

  enum Origin { kScint = 0, kCheren = 1 };
  enum Channel { kS = 0, kC = 1 };

private:
  using Table = std::vector<std::pair<double, double>>;
  static Table makeTable(const std::vector<double>& x, const std::vector<double>& y);
  static double interp(const Table& t, double x); // linear, clamped at the ends
  // <f> over a spectrum dN/dx given as (x, w): x = wavelength [nm] or energy [eV] (isEnergy)
  static double average(const std::vector<double>& x, const std::vector<double>& w, bool isEnergy,
                        const std::function<double(double)>& fOfLambda);
  StatusCode buildEfficiencies(); // fills m_eff
  std::unique_ptr<sipm::SiPMSensor> makeSensor(double signalLength, const std::map<std::string, double>& chParams);

  // services
  SmartIF<IRndmGenSvc> m_randSvc;
  Rndm::Numbers m_rndmFlat; // only used to seed the per-hit local engine
  ServiceHandle<IGeoSvc> m_geoSvc;
  dd4hep::DDSegmentation::BitFieldCoder* m_decoder{nullptr};
  size_t m_cherIdx{0}, m_depthIdx{0};

  // I/O
  mutable k4FWCore::DataHandle<edm4hep::SimCalorimeterHitCollection> m_inScint{"", Gaudi::DataHandle::Reader, this};
  mutable k4FWCore::DataHandle<edm4hep::SimCalorimeterHitCollection> m_inCheren{"", Gaudi::DataHandle::Reader, this};
  mutable k4FWCore::DataHandle<edm4hep::CalorimeterHitCollection> m_outS{"", Gaudi::DataHandle::Writer, this};
  mutable k4FWCore::DataHandle<edm4hep::CalorimeterHitCollection> m_outC{"", Gaudi::DataHandle::Writer, this};
  mutable k4FWCore::DataHandle<edm4hep::CaloHitSimCaloHitLinkCollection> m_linkS{"", Gaudi::DataHandle::Writer, this};
  mutable k4FWCore::DataHandle<edm4hep::CaloHitSimCaloHitLinkCollection> m_linkC{"", Gaudi::DataHandle::Writer, this};
  // MC truth at the p.e. level: number of p.e. produced in each SiPM by each origin (after area + PDE + filter,
  // BEFORE the time window and SimSiPM). One CalorimeterHit per cell with energy = number of p.e.
  // Written for every cell with >= 1 p.e., also when the digi hit is then suppressed by the threshold.
  mutable k4FWCore::DataHandle<edm4hep::CalorimeterHitCollection> m_peSs{"SCEPCal_pe_S_fromScint",
                                                                          Gaudi::DataHandle::Writer, this};
  mutable k4FWCore::DataHandle<edm4hep::CalorimeterHitCollection> m_peSc{"SCEPCal_pe_S_fromCheren",
                                                                          Gaudi::DataHandle::Writer, this};
  mutable k4FWCore::DataHandle<edm4hep::CalorimeterHitCollection> m_peCs{"SCEPCal_pe_C_fromScint",
                                                                          Gaudi::DataHandle::Writer, this};
  mutable k4FWCore::DataHandle<edm4hep::CalorimeterHitCollection> m_peCc{"SCEPCal_pe_C_fromCheren",
                                                                          Gaudi::DataHandle::Writer, this};

  std::array<std::unique_ptr<sipm::SiPMSensor>, 2> m_sensor; // [channel]
  std::array<std::array<double, 2>, 2> m_eff{};              // [channel][origin] = <PDE*T>
  std::vector<double> m_cumFractions;

  // diagnostics [depth][origin] photons in, [depth][channel][origin] p.e. produced (before the time window)
  mutable std::array<std::atomic<unsigned long long>, 4> m_nPh;
  mutable std::array<std::atomic<unsigned long long>, 8> m_nPe;
  mutable std::array<std::atomic<unsigned long long>, 2> m_nPeOut; // [channel] p.e. later than maxT
  mutable std::atomic<unsigned long long> m_nChannelMismatch{0};

  // ---------------- geometry ----------------
  Gaudi::Property<std::string> m_readoutName{this, "readoutName", "SCEPCal_Main", "readout of the SIM hits"};
  Gaudi::Property<std::string> m_cherField{this, "cherenkovField", "cherenkov", "cellID field: SiPM channel / origin"};
  Gaudi::Property<std::string> m_depthField{this, "depthField", "depth", "cellID field: front (0) / rear (1)"};
  // area fractions, indexed by depth. Default: front crystal has only the S SiPM.
  Gaudi::Property<std::vector<double>> m_aS{this, "areaFractionS", {0.36, 0.36}, "A_S / A_face, per depth"};
  Gaudi::Property<std::vector<double>> m_aC{this, "areaFractionC", {0.0, 0.36}, "A_C / A_face, per depth"};

  // ---------------- PDE (+ filter), per channel ----------------
  // Effective efficiency eps[ch][origin] = <PDE_ch(lambda) * T_ch(lambda)>_spectrum(origin).
  // Override (>= 0) only allowed WITHOUT a filter table (a scalar computed for PDE alone would be wrong).
  Gaudi::Property<std::vector<double>> m_S_pdeL{this, "S_pdeWavelength", {}, "S SiPM PDE table: nm"};
  Gaudi::Property<std::vector<double>> m_S_pde{this, "S_pdeValues", {}, "S SiPM PDE table: PDE"};
  Gaudi::Property<std::vector<double>> m_S_fltL{this, "S_filterWavelength", {}, "S filter: nm (empty = no filter)"};
  Gaudi::Property<std::vector<double>> m_S_flt{this, "S_filterTransmission", {}, "S filter: T"};
  Gaudi::Property<double> m_S_effScint{this, "S_effScint", -1., "override eps_S(scint); <0 = compute"};
  Gaudi::Property<double> m_S_effCheren{this, "S_effCheren", -1., "override eps_S(cheren); <0 = compute"};
  Gaudi::Property<std::vector<double>> m_C_pdeL{this, "C_pdeWavelength", {}, "C SiPM PDE table: nm"};
  Gaudi::Property<std::vector<double>> m_C_pde{this, "C_pdeValues", {}, "C SiPM PDE table: PDE"};
  Gaudi::Property<std::vector<double>> m_C_fltL{this, "C_filterWavelength", {}, "C filter: nm (empty = no filter)"};
  Gaudi::Property<std::vector<double>> m_C_flt{this, "C_filterTransmission", {}, "C filter: T"};
  Gaudi::Property<double> m_C_effScint{this, "C_effScint", -1., "override eps_C(scint); <0 = compute"};
  Gaudi::Property<double> m_C_effCheren{this, "C_effCheren", -1., "override eps_C(cheren); <0 = compute"};

  // spectra of the two origins (at the readout face == production spectra: no absorption in the SIM)
  Gaudi::Property<std::vector<double>> m_scSpecE{this, "scintSpectrumEnergy", {}, "scint spectrum: eV"};
  Gaudi::Property<std::vector<double>> m_scSpecW{this, "scintSpectrumWeights", {}, "scint spectrum: dN/dE"};
  Gaudi::Property<double> m_cherLmin{this, "cherenLambdaMin", 253., "Cherenkov spectrum (flat in E): min nm"};
  Gaudi::Property<double> m_cherLmax{this, "cherenLambdaMax", 1127., "Cherenkov spectrum (flat in E): max nm"};

  // ---------------- scintillation time profile (applied to scint-ORIGIN p.e. in both channels) ----------------
  Gaudi::Property<std::vector<double>> m_scintDecayTimes{this, "scintDecayTimes", {2.8}, "decay times, ns"};
  Gaudi::Property<std::vector<double>> m_scintDecayFractions{this, "scintDecayFractions", {1.0}, "photon fractions"};

  // ---------------- SiPM response (common to both sensors) ----------------
  Gaudi::Property<double> m_sampling{this, "sampling", 0.1, "ns"};
  Gaudi::Property<double> m_risetime{this, "risetime", 1., "ns"};
  Gaudi::Property<double> m_falltimeFast{this, "falltimeFast", 6.5, "ns"};
  Gaudi::Property<double> m_sipmSize{this, "SiPMsize", 6.0, "mm"};
  Gaudi::Property<double> m_cellPitch{this, "cellpitch", 50., "um"};
  Gaudi::Property<double> m_recovery{this, "recovery", 10., "ns"};
  Gaudi::Property<double> m_Dcr{this, "DCR", 120e3, "Hz"};
  Gaudi::Property<double> m_Xt{this, "Xtalk", 0.01, ""};
  Gaudi::Property<double> m_afterpulse{this, "afterpulse", 0.03, ""};
  Gaudi::Property<double> m_snr{this, "SNR", 20., "dB"};
  Gaudi::Property<std::map<std::string, double>> m_params{this, "params", {}, "extra SimSiPM properties (both)"};
  Gaudi::Property<double> m_gateStart{this, "gateStart", 5., "ns"};
  Gaudi::Property<double> m_thres{this, "threshold", 1.5, "p.e."};
  Gaudi::Property<double> m_maxPeTime{this, "maxPeTime", -1., "drop p.e. later than this; <=0: gateStart+gateLength"};
  Gaudi::Property<double> m_suppressionThreshold{this, "suppressionThreshold", 0.001, "min integral"};

  // ---------------- per channel ----------------
  Gaudi::Property<double> m_S_sigLength{this, "S_signalLength", 755., "ns"};
  Gaudi::Property<double> m_S_gateL{this, "S_gateLength", 750., "ns"};
  Gaudi::Property<double> m_S_scaleADC{this, "S_scaleADC", 1., "integral -> GeV"};
  Gaudi::Property<std::map<std::string, double>> m_S_params{this, "S_params", {}, "SimSiPM properties, S only"};
  Gaudi::Property<double> m_C_sigLength{this, "C_signalLength", 745., "ns"};
  Gaudi::Property<double> m_C_gateL{this, "C_gateLength", 740., "ns"};
  Gaudi::Property<double> m_C_scaleADC{this, "C_scaleADC", 1., "integral -> GeV"};
  Gaudi::Property<std::map<std::string, double>> m_C_params{this, "C_params", {}, "SimSiPM properties, C only"};
};

#endif
