#pragma once

// One of the G1's DSP56303s, emulated with dsp56kEmu, attached to the HI08 register the CPU sees.
//
// The G1 boots its DSPs through the host port (HI08): the DSP boot ROM receives length,
// address and words, and jumps to the program. DSP 3 first gets a short loader program
// (PLL, serial ports, codec) that ends with `jmp $FF0000`, i.e. it returns to its boot ROM
// to receive the sound program afterwards. That jump is detected here and the boot re-armed.
//
//
// The CPU drives: each DSP catches up (catchUp) to the CPU's time, on its own thread or on
// the CPU thread (see g1mc.h), and whenever the CPU reads or writes its port.

#include "dsp56kEmu/dsp.h"
#include "dsp56kEmu/dspBootCode.h"
#include "dsp56kEmu/memory.h"
#include "dsp56kEmu/peripherals.h"
#include "g1cycleprofile.h"
#include "g1probe.h"

#include <atomic>
#include <cstdint>
#include <array>
#include <functional>
#include <deque>
#include <map>
#include <string>
#include <memory>
#include <vector>

namespace mc68k { class Hdi08; }

namespace g1
{
	class Dsp
	{
	public:
		Dsp(mc68k::Hdi08& _hdiUc, uint32_t _index);

		// The link between two DSPs, in blocks: the receiver takes the block from this many ago, plus
		// one while its DMA writes it (writeLinkRing), and its routine a sample later: LinkLatency + 2
		// samples a DSP, measured (g1probetest). The scope's probes make up for it.
		static constexpr uint64_t LinkLatency = 8;

		dsp56k::DSP& dsp() { return m_dsp; }
		dsp56k::HDI08& hdi08() { return m_periph.getHI08(); }
		dsp56k::Peripherals56303& periph() { return m_periph; }

		bool booted() const { return m_booted; }
		uint32_t bootCount() const { return m_bootCount; }
		uint32_t index() const { return m_index; }
		uint64_t stalls() const { return m_stalls; }
		// Issue #17: the JIT could not generate a block. After one retry with its cache emptied,
		// the DSP is given up: it stops running and gives silence on time, and the rest goes on.
		bool jitFailed() const { return m_jitDead; }
		const std::string& jitFailure() const { return m_jitFailure; }
		uint32_t jitRecoveries() const { return m_jitRecoveries; }
		uint64_t audioFrames() const { return m_audioFrames; }
		uint64_t hostWords() const { return m_hostWords; }
		uint64_t irqdCount() const { return m_irqdCount; }
		uint64_t irqdOverruns() const { return m_irqdOverruns; }	// sample clocks that found the last block still running
		uint64_t laChanges() const { return m_laChanges; }	// times a loop end has been moved
		const std::map<uint32_t, uint64_t>& servicedVectors() const { return m_servicedVectors; }
		uint32_t lastVector() const { return m_lastVector; }
		std::map<uint32_t, uint64_t>& pcWatch() { return m_pcWatch; }
		uint64_t hostCommands() const { return m_hostCommands; }
		// G1_HOSTRACE (local): host commands written while the one before was still waiting. The HI08
		// holds one (HC in CVR) and a host should wait for it to clear; here the DSP is run on until it
		// has taken the first, on the hardware the second replaces it or is lost. Counted with the
		// DSP's PC (what it was busy with), the 68k's PC (who wrote) and the DSP cycles it took.
		struct HostRace { uint64_t count = 0, maxWait = 0, sumWait = 0; std::map<uint32_t, uint64_t> dspPcs, ucPcs; };
		const HostRace& hostRace() const { return m_hostRace; }
		// The same for words: one written while HRX still held the one before (the DSP had not taken it),
		// with how long the DSP then took. The HI08 has TX in front of HRX, so one such word waits there
		// on the hardware; what matters is whether the next command comes before the DSP has taken it.
		const HostRace& hostWordRace() const { return m_hostWordRace; }
		// G1_R1CHECK (local): the OS's sample interrupt saves x, y, a, b and r2-r5 on its own stack
		// (the handler's first words) and not r1. An audio-rate module that writes r1 therefore hands
		// the interrupted control-rate code another r1. Counted: sample interrupts, those that came
		// back with r1 changed, those of them that resume at an instruction that uses r1 (`bra r1`,
		// or a move through (r1)), and where they resumed. Needs G1_JITBLOCK=1 to mean anything: the
		// JIT takes interrupts between blocks only, and a block runs up to its branch, so `move x1,r1`
		// and the `bra r1` after it are never parted otherwise (which is why the bench never showed
		// what a real 56303 does, 2026-12-13/14).
		struct R1Check { uint64_t interrupts = 0, changed = 0, atUse = 0; std::map<uint32_t, uint64_t> resumeAtUse; uint32_t firstBadResume = 0; uint64_t firstBadCycle = 0; };
		const R1Check& r1Check() const { return m_r1; }
		void setHostPcProvider(std::function<uint32_t()> _f) { m_hostPc = std::move(_f); }
		uint64_t wordsToHost() const { return m_wordsToHost; }
		uint64_t execBlocks() const { return m_execBlocks; }
		uint64_t idleSkips() const { return m_idleSkips; }	// times whole idle-loop iterations were skipped
		void startCycleProfile(); // stopped DSP, after the note; G1_JITBLOCK=1 only
		bool printCycleProfile(FILE* _out) const { return m_cycleProfile->print(_out, m_index); }

		// Meter: peak (absolute value, signed 24-bit) per ESSI, slot and TX line since the
		// last reset. Useful to find out where the audio comes out.
		static constexpr uint32_t MeterSlots = 4, MeterLines = 3;
		using Meter = std::array<std::array<std::array<uint32_t, MeterLines>, MeterSlots>, 2>;
		const Meter& meter() const { return m_meter; }
		void resetMeter() { m_meter = {}; }
		uint32_t lastSlotCount(uint32_t _essi) const { return m_slotCount[_essi]; }

		// Receives every frame leaving an ESSI: (essi, TX0 slot 0, TX0 slot 1), signed 24-bit.
		// Useful to record or replay the output.
		using AudioCallback = std::function<void(uint32_t, int32_t, int32_t)>;
		void setAudioCallback(AudioCallback _cb) { m_audioCallback = std::move(_cb); }

		// Audio chain: what leaves this DSP's ESSIs enters the next DSP's.
		void setNext(Dsp* _next) { m_next = _next; if(_next) _next->m_hasUpstream = true; }
		uint64_t chainedFrames() const { return m_chainedFrames; }

		// Peak of each channel this DSP sends to the next (9 on ESSI0 and 9 on ESSI1), 24-bit,
		// since the last reset. Tells which DSP carries the voice and on which channel.
		using LinkPeak = std::array<uint32_t, 18>;
		const LinkPeak& linkPeak() const { return m_linkPeak; }
		void resetLinkPeak() { m_linkPeak = {}; }
		// How many times this DSP wanted a block from the previous one that had not been handed on
		// yet, and took silence instead (readLink): the threads handed the link on late (issue
		// #65). A serial run (G1_THREADS=0) is the reference. Read from any thread.
		uint64_t linkMisses() const { return m_linkMisses.load(std::memory_order_relaxed); }

		// Receives each block's output (one sample at 96 kHz): outputs 1/2 (ESSI0) and 3/4
		// (ESSI1), signed 24-bit. With DSP 3's sound program, that is what goes to the codec.
		// Delivered in flushAudio.
		using BlockCallback = std::function<void(int32_t, int32_t, int32_t, int32_t)>;
		void setBlockCallback(BlockCallback _cb) { m_blockCallback = std::move(_cb); }

		// Audio inputs (L, R), signed 24-bit: requested once per block (96 kHz), on this DSP's
		// thread. Only the first DSP of the chain uses them: it is the one that receives the codec.
		using InputProvider = std::function<void(int32_t&, int32_t&)>;
		void setInputProvider(InputProvider _p) { m_inputProvider = std::move(_p); }

		// A view's probe into this DSP (g1probe.h: g1gui's scope), made the first time it is asked
		// for and kept as long as this DSP. The window's thread only. Until then the sample clock
		// pays one atomic load for it; its channels turned off, one more.
		Probe& probe()
		{
			if(!m_probeOwned)
			{
				m_probeOwned = std::make_unique<Probe>();
				m_probe.store(m_probeOwned.get(), std::memory_order_release);
			}
			return *m_probeOwned;
		}
		bool hasProbe() const { return m_probe.load(std::memory_order_acquire) != nullptr; }

		// Runs the DSP up to _cycles cycles (or up to a limit if it is waiting).
		// It can run on its own thread: what leaves the ESSIs stays in its own queue. With
		// _toHost false, the word for the CPU is left in the DSP's port: a worker thread must not
		// touch the CPU's side of the HI08, which the CPU thread reads at every instruction.
		void catchUp(uint64_t _cycles, bool _toHost = true);

		// Hands one waiting word to the CPU's side of the HI08, as catchUp does. CPU thread only.
		void deliverToHost() { transferToHost(); }

		// Hands on what left the ESSIs since the last time: to the next DSP's input and to the
		// audio callback. Only from the CPU thread, with the DSPs stopped.
		void flushAudio();

	private:
		void armBoot();
		void onBootFinished();
		void hostWord(uint32_t _word);
		void hostCommand(uint8_t _vector);
		uint8_t readIsr(uint8_t _isr);
		bool transferToHost();
		void runUntil(uint64_t _cycles);
		template<bool Profile> void runUntilImpl(uint64_t _cycles);
		bool skipIdle(uint64_t _target);
		bool idleLoopInPlace() const;
		void drainAudio();
		void codecTick();
		bool irqdEnabled();
		void tapBlock();
		void onLaChanged();
		void tapLink(uint64_t _block);
		void readLink(uint32_t _essi, dsp56k::Audio::RxFrame& _frame);
		void writeLinkRing(uint64_t _sample);

		mc68k::Hdi08& m_hdiUc;
		const uint32_t m_index;

		dsp56k::DefaultMemoryValidator m_validator;
		dsp56k::PeripheralsNop m_periphNop;
		dsp56k::Peripherals56303 m_periph;
		dsp56k::Memory m_memory;
		dsp56k::DSP m_dsp;
		std::unique_ptr<dsp56k::DspBoot> m_boot;

		bool m_booted = false;
		bool m_interpreter = false;	// G1_INTERP
		dsp56k::TWord m_lastLa = 0;
		bool m_noLaFix = false;
		uint64_t m_laChanges = 0;
		uint32_t m_bootCount = 0;
		uint64_t m_stalls = 0;
		bool onJitFailure();				// true: retry, false: the DSP is given up
		void runDead(uint64_t _cycles);		// silent blocks on the sample clock instead of running
		bool m_jitDead = false;
		std::string m_jitFailure;
		uint32_t m_jitRecoveries = 0;
		uint64_t m_lastJitRecovery = 0;		// DSP cycles
		uint64_t m_deadCycles = 0;			// where runDead has got to
		uint64_t m_audioFrames = 0;
		uint64_t m_hostWords = 0, m_hostCommands = 0, m_wordsToHost = 0;
		HostRace m_hostRace, m_hostWordRace;
		R1Check m_r1;
		bool m_r1On = false, m_r1Armed = false, m_r1In = false;
		// G1_CYCLE_STRETCH=percent (local, a diagnostic only): every instruction costs that much more,
		// as a stand-in for what a real 56303 spends and this core does not count (its cycle table is
		// "no interlocks with previous instructions"). It moves where in the control chain the sample
		// interrupt lands, which is what decides whether the r1 race is hit. Not a model of the chip.
		uint32_t m_stretchPct = 0, m_stretchAcc = 0;
		uint32_t m_r1Entry = 0, m_r1Resume = 0;
		void r1CheckStep();
		bool m_r1Poison = false;
		std::function<uint32_t()> m_hostPc;
		uint64_t m_execBlocks = 0;
		// The OS's idle loop (skipIdle): the state at its first instruction, the last time round.
		struct IdleState
		{
			bool valid = false, stable = false;
			uint64_t instructions = 0, cycles = 0, dInstructions = 0, dCycles = 0;
			dsp56k::DspRegs regs{};
			uint32_t pipeline = 0;	// DSP::getPipelineStallState()
		};
		IdleState m_idle;
		bool m_idleSkip = true;	// G1_NO_IDLE_SKIP turns it off
		uint64_t m_idleSkips = 0;
		std::unique_ptr<CycleProfile> m_cycleProfile;
		uint64_t m_nextIrqd = 0, m_irqdCount = 0, m_irqdOverruns = 0;
		bool m_irqdPending = false;	// an IRQD injected and not serviced yet
		std::map<uint32_t, uint64_t> m_servicedVectors;
		uint32_t m_lastVector = 0;
		std::map<uint32_t, uint64_t> m_pcWatch;	// PCs to watch (diagnostics only)
		// G1_DSPTRACE=dsp,pc,arg (diagnostics): a ring of the last JIT blocks of that DSP.
		struct TraceStep { uint32_t pc, r6, n6, sr, mode, sp, la; };
		std::vector<TraceStep> m_trace;
		size_t m_tracePos = 0;
		bool m_traceOn = false;
		uint32_t m_tracePc = 0, m_traceArg = 0, m_traceLastPc = 0, m_traceRepeat = 0;
		void traceStep();
		Meter m_meter{};
		AudioCallback m_audioCallback;
		Dsp* m_next = nullptr;
		bool m_hasUpstream = false;
		bool m_rxPerWord = false;	// G1_ESSI_RX_PER_WORD: the link through the ESSI receivers and their DMA, word by word
		struct LinkBlock { uint64_t index; std::array<dsp56k::TWord, 18> words; };
		std::vector<LinkBlock> m_linkOut;	// this DSP's blocks, pending flushAudio
		std::deque<LinkBlock> m_linkIn;		// blocks from the previous DSP
		LinkPeak m_linkPeak{};
		std::atomic<uint64_t> m_linkMisses{0};
		std::array<dsp56k::TWord, 2> m_craSeen{};
		uint32_t m_codecTicks = 0;	// DSP 0: ESSI ticks into the current sample (codecTick)
		BlockCallback m_blockCallback;
		std::atomic<Probe*> m_probe{nullptr};
		std::unique_ptr<Probe> m_probeOwned;
		InputProvider m_inputProvider;
		std::array<int32_t, 2> m_input{};
		using BlockFrame = std::array<dsp56k::TWord, 4>;
		std::vector<BlockFrame> m_blocks;	// pending flushAudio
		struct StagedFrame { uint32_t slots; std::array<dsp56k::TWord, 4> v; };
		std::array<std::vector<StagedFrame>, 2> m_staged;	// per ESSI, pending flushAudio
		uint64_t m_chainedFrames = 0;
		std::array<uint32_t, 2> m_slotCount{};
	};
}
