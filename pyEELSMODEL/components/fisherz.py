"""
copyright University of Antwerp 2021
author: Jo Verbeeck and Daen Jannis
"""
from pyEELSMODEL.core.component import Component
from pyEELSMODEL.core.parameter import Parameter
from scipy.special import beta
import numpy as np


class FisherZ(Component):
    """
    A Fisher's Z component. On Wikipedia the distribution is given (which is normalized) with centre around 0. I added centre parameter and replaced normalizing factor by amplitude A parameter
    
        TODO Instead of having parameters a and b have a parameter fwhm and b if possible?

    Parameters
    ----------
    specshape : Spectrumshape
        The spectrum shape used to model

    A:  float
        Front factor of the Fisher'Z function (note: this is not the actual amplitude)

    centre: float
        The peak position (=mode=centre) of the Fisher's Z function.

    a: float
        first degree of freedom of Fisher's Z function.

    b: float
        second degree of freedom of Fisher's Z function.

    Returns
    -------
    """

    def __init__(self, specshape, A, centre, a, b):
        super().__init__(specshape)

        p1 = Parameter('A', A)
        p1.setlinear(True)
        p1.setboundaries(0, np.Inf)
        p1.sethasgradient(True)
        self._addparameter(p1)

        p2 = Parameter('centre', centre)
        #p2.setlinear(False) #this is by default
        p2.setboundaries(-10, np.Inf)
        p2.sethasgradient(True)
        self._addparameter(p2)

        p3 = Parameter('a', a)
        #p3.setlinear(False) #this is by default
        p3.setboundaries(0, np.Inf)
        p3.sethasgradient(True)
        self._addparameter(p3)

        p4 = Parameter('b', b)
        #p4.setlinear(False) #this is by default
        p4.setboundaries(0, np.Inf)
        p4.sethasgradient(True)
        self._addparameter(p4)

        self._setname('FisherZ')

    def calculate(self):
        p1 = self.parameters[0]
        p2 = self.parameters[1]
        p3 = self.parameters[2]
        p4 = self.parameters[3]
        if p1.ischanged() or p2.ischanged() or p3.ischanged() or p4.ischanged():
            A=p1.getvalue()
            centre = p2.getvalue()
            a = p3.getvalue()
            b = p4.getvalue()
            self.data = self.FisherZ_function(A, centre, a, b)
        self.setunchanged()  # put parameters to unchanged

    def FisherZ_function(self, A, centre, a, b):
        #return (A*np.exp(a*(self.energy_axis-centre)))/((a*np.exp(2*(self.energy_axis-centre))+b)**((a+b)/2))
        return A*(2*a**(a/2)*b**(b/2)*np.exp(a*(self.energy_axis-centre)))/((a*np.exp(2*(self.energy_axis-centre))+b)**((a+b)/2)*beta(a/2,b/2))

    def getgradient(self, parameter):
        p1 = self.parameters[0]
        p2 = self.parameters[1]
        p3 = self.parameters[2]
        p4 = self.parameters[3]
        A = p1.getvalue()
        centre = p2.getvalue()
        a = p3.getvalue()
        b = p4.getvalue()
        en = self.energy_axis

        if parameter == p1:
            self.gradient[0] = self.FisherZ_function(1,centre,a,b)
            return self.gradient[0]
        if parameter == p2:
            self.gradient[1] = (A*a*(a+b)*np.exp((en-centre)*(2+a))) / (a*np.exp(2*(en-centre))+b)**((a+b+2)/2) - a*FisherZ_function(A, centre, a, b)
            return self.gradient[1]
        if parameter == p3:
            self.gradient[2] = FisherZ_function(A,centre,a,b)* ( en - (0.5*np.log(a*np.exp(2*(en-centre))+b)+ (a+b)/2*(np.exp(2*(en-centre)))/(a*np.exp(2*(en-centre))+b)   ))
            return self.gradient[2]
        if parameter == p4:
            self.gradient[3] = -FisherZ_function(A, centre, a, b) * (  (a+b)/(2*(a*np.exp(2*(en-centre))+b))    +(np.log(a*np.exp(2*(en-centre))+b) )/2     )
            return self.gradient[3]

        return None