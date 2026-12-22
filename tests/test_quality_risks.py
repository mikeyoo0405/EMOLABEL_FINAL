import unittest
from unittest.mock import patch
from emolabel2.quality import review_risks
from emolabel2.output_dataset import validate_audio


class QualityRiskTests(unittest.TestCase):
    def risk(self,**changes):
        values=dict(transcript='한국어 대사입니다',speech_ratio=.8,cuts_speech=False,overlap=0,face={'status':'stable'})
        values.update(changes)
        return review_risks(**values)

    def test_boundary_overlap_never_auto_deletes(self):
        r=self.risk(cuts_speech=True,overlap=.8)
        self.assertIn('speech_boundary_cut',r['reasons'])
        self.assertIn('high_overlap',r['reasons'])
        self.assertFalse(r['automatic_rejection'])

    def test_measured_zero_speech_differs_from_unmeasured(self):
        self.assertIn('low_speech_ratio',self.risk(speech_ratio=0)['reasons'])
        self.assertNotIn('low_speech_ratio',self.risk(speech_ratio=None)['reasons'])

    def test_music_and_multi_speaker_are_not_claimed_detected(self):
        r=self.risk(transcript='',face={'status':'stable','multiple_frames':5})
        self.assertIn('vad_stt_disagreement',r['reasons'])
        self.assertIn('multiple_faces_not_speakers',r['reasons'])
        self.assertEqual(r['music_or_effects'],'not_measured')
        self.assertEqual(r['overlapping_speakers'],'not_measured')

    def test_promo_title_is_hint_not_rejection(self):
        r=self.risk(title='드라마 10회 예고')
        self.assertIn('promotional_title_hint',r['reasons'])
        self.assertFalse(r['automatic_rejection'])

    def test_face_absent_failed_and_unavailable_are_distinct(self):
        self.assertIn('no_face_detected',self.risk(face={'status':'none'})['reasons'])
        for status in ('failed','unavailable'):
            r=self.risk(face={'status':status})
            self.assertIn('face_unverified',r['reasons'])
            self.assertNotIn('no_face_detected',r['reasons'])

    def test_nonfinite_export_duration_is_rejected(self):
        info={'streams':[{'codec_type':'audio','codec_name':'pcm_s16le','sample_rate':'16000','channels':1}], 'format':{'duration':'nan'}}
        with patch('emolabel2.output_dataset.probe',return_value=info):
            with self.assertRaisesRegex(ValueError,'duration'):validate_audio('synthetic',3)
        info['format']['duration']='3'
        with patch('emolabel2.output_dataset.probe',return_value=info):
            with self.assertRaisesRegex(ValueError,'duration'):validate_audio('synthetic',float('inf'))
