import sys
from pathlib import Path
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/qa1_validation'))
sys.path.insert(0,str(ROOT/'experiments/qa1_audio_only'))
sys.path.insert(0,str(ROOT/'src'))
from checks import check_partition,direct_mfcc,rms_checks
from acoustic_pilot import acoustic_frames
from score_reference import SHA,validate_reference,diarization_scores,word_scores
from signal_methods import mfcc_frames


class ValidationTests(unittest.TestCase):
    def test_blank_reference_cannot_be_scored(self):
        d={'call_id':'1','audio_sha256':SHA,'speaker_segments':[],'reviewed_regions':[],'transcript_complete':False}
        self.assertEqual(validate_reference(d),(False,False))
        d['transcript_complete']=True
        with self.assertRaises(ValueError): validate_reference(d)

    def test_timing_reference_requires_explicit_completion(self):
        d={'call_id':'1','audio_sha256':SHA,'reviewed_regions':[{'start':0,'end':1}],
           'speaker_segments':[{'start':0,'end':1,'speaker':'A'}]}
        with self.assertRaises(ValueError): validate_reference(d)

    def test_wrong_call_reference_rejected(self):
        with self.assertRaises(ValueError): validate_reference({'call_id':'2','audio_sha256':SHA})

    def test_partition_rejects_gap(self):
        with self.assertRaises(ValueError): check_partition([{'start':0,'end':.5,'speakers':['0']},{'start':.6,'end':1,'speakers':[]}],1)

    def test_mfcc_equations_match_and_detect_a_changed_coefficient(self):
        signal=np.random.default_rng(5).normal(size=1600)
        stored,times=mfcc_frames(signal,0,.1)
        frames=np.stack([signal[round(t[0]*16000):round(t[0]*16000)+480] for t in times])
        direct=direct_mfcc(frames)
        np.testing.assert_allclose(direct,stored,atol=1e-10)
        stored[0,3]+=.1
        self.assertGreater(np.max(abs(direct-stored)),.09)

    def test_rms_uses_original_local_grid_at_large_absolute_offset(self):
        rate=8000
        signal=np.random.default_rng(4).normal(size=rate*3)*.01
        span={'start':1.2300625,'end':2.6783125,'interval_id':0,'part':1,'speakers':['0']}
        frames,quality=acoustic_frames(signal,rate,span)
        first=round(quality['analysis_start']*rate);last=round(quality['analysis_end']*rate)
        checks=rms_checks(signal[first:last],rate,first,frames)
        self.assertEqual(checks['maximum_original_grid_error_db'],0)
        self.assertGreater(checks['absolute_time_rounding_affected_centers'],0)

    def test_word_errors_are_not_assumed_from_model_agreement(self):
        s=word_scores('please send an ambulance','please send ambulance now')
        self.assertEqual(s['reference_word_count'],4)
        self.assertEqual(s['substitutions']+s['insertions']+s['deletions'],2)
        self.assertEqual(s['wer'],.5)

    def test_diarization_permutation_and_overlap(self):
        reference=[{'start':0,'end':2,'speaker':'A'},{'start':1,'end':3,'speaker':'B'}]
        hypothesis=[{**r,'speaker':{'A':'1','B':'0'}[r['speaker']]} for r in reference]
        s=diarization_scores(reference,hypothesis,[{'start':0,'end':3}])
        self.assertEqual(s['der']['diarization error rate'],0)
        self.assertEqual(s['overlap']['recall'],1)

    def test_missing_overlap_speech_is_penalized(self):
        reference=[{'start':0,'end':2,'speaker':'A'},{'start':1,'end':3,'speaker':'B'}]
        hypothesis=[{'start':0,'end':2,'speaker':'0'},{'start':2,'end':3,'speaker':'1'}]
        s=diarization_scores(reference,hypothesis,[{'start':0,'end':3}])
        self.assertAlmostEqual(s['der']['diarization error rate'],.25)
        self.assertEqual(s['overlap']['recall'],0)
        self.assertIsNone(s['overlap']['precision'])

    def test_unreviewed_time_is_not_scored(self):
        reference=[{'start':0,'end':1,'speaker':'A'}]
        hypothesis=[{'start':0,'end':1,'speaker':'0'},{'start':2,'end':3,'speaker':'1'}]
        s=diarization_scores(reference,hypothesis,[{'start':0,'end':1}])
        self.assertEqual(s['der']['diarization error rate'],0)
        self.assertEqual(s['reviewed_seconds'],1)


if __name__=='__main__': unittest.main()
