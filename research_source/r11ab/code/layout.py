"""Explicit run identity for the before/after process-order repair."""
import os
def native_mode():return os.environ.get('R11AB_VERSION')=='native_mode'
def aligned():return os.environ.get('R11AB_VERSION') in ('aligned','native_mode')
def folder(phase):
    if aligned() and phase in ('A','B','B_paired'):return ('A' if phase=='A' else 'B')+suffix()
    return 'B_paired' if phase=='B' else phase
def endpoint(i):return f'r11ab/resources/pluto{i+(4 if native_mode() else 2 if aligned() else 0)}.json'
def suffix():return '_native_mode' if native_mode() else '_aligned' if aligned() else ''
